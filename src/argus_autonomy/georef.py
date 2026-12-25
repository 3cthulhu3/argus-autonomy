"""Georeferencing error: a world model for it, and a decision test that accounts for it.

v1.x assumes that a reading reported for a cell was taken over that cell. A drone without
ground control places its pixels metres away from where they were measured, by an offset that
is SHARED by the whole footprint and changes between looks. A static heat source then appears
to wander, and to a test whose evidence is growth, wandering looks like growth.

Definitions (all offsets in cells, (row, col)):
  offset e_t   a reading reported for cell c was taken over the square cell centred at c + e_t.
  footprint mixing (world and test)
               the reading's hit probability is the area-weighted mean of the class hit rates
               of the (at most four) cells that this square overlaps.

World (``GeorefError``):  e_t = d_t + j_t,  j_t ~ N(0, sigma_jitter^2 I) independent per look
(attitude), d_t a stationary first-order Gauss-Markov process with standard deviation
sigma_drift and correlation time tau (GNSS). sigma is per axis.

Test (``OffsetTest``): within each hypothesis H the offset is a nuisance variable that is
integrated out on a lattice of offsets q with prior weights pi_t(q):

  p(z | H, past) = sum_q pi_t(q) prod_c p(z_c | H, past, q)                         (1)
  b(x)  <-  sum_q p(q | z, H) b_q(x),   b_q = the cell-wise Bayes update given q    (2)

(1) is exact for one reading; for a footprint it neglects that neighbouring readings overlap
the same ground cell. (2) is assumed-density filtering: the correlation between cells that
the shared offset induces is projected out after every look. With ``track=True`` pi_t is the
Gauss-Markov prediction from the previous posterior instead of the stationary prior. With
sigma = 0 the lattice has one point and the test is the v1.x test exactly.

The test assumes area-weighted mixing even where the world uses "max". Giving it the "max" rule
as an alternative was tried and dropped: 26-49 % of real fires were then dismissed on screening
seeds. Under "max" no single cell has to be the source of a hit, and after the projection (2) a
static source can creep outwards one cell per look at no cost, which is what growth looks like
(docs/design/v2.6-georeferencing.md, section 4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .config import EMPTY, K_CLASSES
from .hypothesis import MultiModelTest
from .perception import EPS, LOG_FLOOR, CategoricalFilter

CORNERS = np.array([(0, 0), (0, 1), (1, 0), (1, 1)])


@dataclass(frozen=True)
class GeorefError:
    """Offset process of the simulated drone. Every value is explicit: there is no default error."""
    sigma_jitter_m: float
    sigma_drift_m: float
    tau_s: float
    mixing: str            # "area": area-weighted hit rate; "max": the hottest overlapped cell decides

    def __post_init__(self):
        if min(self.sigma_jitter_m, self.sigma_drift_m) < 0 or self.tau_s <= 0:
            raise ValueError("standard deviations must be >= 0 and tau_s > 0")
        if self.mixing not in ("area", "max"):
            raise ValueError(f"unknown mixing {self.mixing!r}")


class OffsetProcess:
    """Samples e_t in cells, one value per tick, from its own random stream."""

    def __init__(self, err: GeorefError, cell_m: float, dt_s: float, seed: int):
        self.rng = np.random.default_rng([seed, 0x6E0])     # leaves the v1.x streams untouched
        self.sj, self.sd = err.sigma_jitter_m / cell_m, err.sigma_drift_m / cell_m
        self.rho = float(np.exp(-dt_s / err.tau_s))
        self.d = self.sd * self.rng.standard_normal(2)

    def step(self) -> np.ndarray:
        e = self.d + self.sj * self.rng.standard_normal(2)
        self.d = self.rho * self.d + self.sd * np.sqrt(1 - self.rho ** 2) * self.rng.standard_normal(2)
        return e


def bilinear(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integer base cells and the four overlap weights (order ``CORNERS``) of offsets e (..., 2)."""
    base = np.floor(e).astype(int)
    f = e - base
    w = np.stack([(1 - f[..., 0]) * (1 - f[..., 1]), (1 - f[..., 0]) * f[..., 1],
                  f[..., 0] * (1 - f[..., 1]), f[..., 0] * f[..., 1]], axis=-1)
    return base, w


def _overlapped(fp: tuple[slice, slice], base: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the cells overlapped by each reported cell: (..., 4, h, w), clipped to the map."""
    rr = np.arange(fp[0].start, fp[0].stop)[:, None]
    cc = np.arange(fp[1].start, fp[1].stop)[None, :]
    b = base[..., None, :] + CORNERS                                       # (..., 4, 2)
    r = np.clip(b[..., 0][..., None, None] + rr, 0, n - 1)
    c = np.clip(b[..., 1][..., None, None] + cc, 0, n - 1)
    return np.broadcast_arrays(r, c)


def displaced_rates(classes: np.ndarray, fp: tuple[slice, slice], e: np.ndarray, rates: np.ndarray,
                    mixing: str) -> np.ndarray:
    """Outcome probabilities (h, w, n_out) of the reported cells when the look is displaced by e.

    ``rates`` is (K_CLASSES, n_out). "max" lets the overlapped cell with the highest rate of the
    LAST outcome (a hit; "hot") decide, whatever its share: a small hot source fills any pixel.
    """
    base, w = bilinear(np.asarray(e, float))
    r, c = _overlapped(fp, base, classes.shape[0])                         # (4, h, w)
    p = rates[classes[r, c]]                                               # (4, h, w, n_out)
    if mixing == "area":
        return np.tensordot(w, p, axes=1)
    pick = np.where((w > 1e-12)[:, None, None], p[..., -1], -np.inf).argmax(axis=0)
    return np.take_along_axis(p, pick[None, ..., None], axis=0)[0]


def sample_outcomes(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One categorical draw per cell from (h, w, n_out); uses one uniform per cell, as v1.x does."""
    y = (rng.random(p.shape[:-1])[..., None] > np.cumsum(p, axis=-1)).sum(axis=-1)
    return np.minimum(y, p.shape[-1] - 1).astype(np.int8)


@dataclass(frozen=True)
class OffsetModel:
    """What the test believes about the offset: per-axis sigma, drift share and correlation time."""
    sigma_m: float           # total per-axis standard deviation
    drift_share: float       # share of the VARIANCE that drifts (used only when track=True)
    tau_s: float
    track: bool
    step: float = 0.4        # lattice spacing in cells (numerical, checked in the tests)
    n_sigma: float = 2.5     # lattice half-width

    def __post_init__(self):
        if self.sigma_m < 0 or not 0 <= self.drift_share <= 1 or self.tau_s <= 0:
            raise ValueError("sigma_m >= 0, 0 <= drift_share <= 1 and tau_s > 0 are required")


class _Lattice:
    def __init__(self, m: OffsetModel, cell_m: float, dt_s: float):
        s = m.sigma_m / cell_m
        half = int(np.ceil(m.n_sigma * s / m.step)) if s > 0 else 0
        ax = m.step * np.arange(-half, half + 1)
        self.q = np.stack(np.meshgrid(ax, ax, indexing="ij"), -1).reshape(-1, 2)
        self.base, self.w = bilinear(self.q)
        self.track = m.track and s > 0

        def norm1(mat):                       # rows are destinations; columns (origins) sum to one
            return mat / mat.sum(axis=0, keepdims=True)

        g = np.exp(-0.5 * (ax / s) ** 2) if s > 0 else np.ones(1)
        self.stationary = np.log(np.outer(g, g).ravel() / g.sum() ** 2)
        if self.track:
            sd, sj = s * np.sqrt(m.drift_share), s * np.sqrt(1 - m.drift_share)
            rho = np.exp(-dt_s / m.tau_s)
            v = max(sd * np.sqrt(1 - rho ** 2), 0.35 * m.step)             # never finer than the lattice
            self.trans = norm1(np.exp(-0.5 * ((ax[:, None] - rho * ax[None, :]) / v) ** 2))
            self.jit = norm1(np.exp(-0.5 * ((ax[:, None] - ax[None, :]) / max(sj, 0.35 * m.step)) ** 2))
            gd = np.exp(-0.5 * (ax / max(sd, 0.35 * m.step)) ** 2)
            self.drift0 = np.outer(gd, gd) / gd.sum() ** 2


class OffsetFilter:
    """Wraps a ``CategoricalFilter`` with a belief over the shared offset of each look."""

    def __init__(self, f: CategoricalFilter, lat: _Lattice):
        self.f, self.lat = f, lat
        self.drift = lat.drift0.copy() if lat.track else None

    def __getattr__(self, name):              # probs, prob, p_hit, L, cls ... : the planner's view is unchanged
        if name == "f":
            raise AttributeError(name)
        return getattr(self.f, name)

    def predict(self) -> None:
        self.f.predict()

    def tick(self) -> None:
        """One time step of the drift, looked or not."""
        if self.drift is not None:
            self.drift = self.lat.trans @ self.drift @ self.lat.trans.T

    def _log_prior_q(self) -> np.ndarray:
        if self.drift is None:
            return self.lat.stationary
        return np.log(np.maximum((self.lat.jit @ self.drift @ self.lat.jit.T).ravel(), 1e-300))

    def assimilate(self, fp: tuple[slice, slice], y: np.ndarray, rates: np.ndarray) -> float:
        """log p(y | H, past) by (1), then the update (2). ``y`` holds outcome indices."""
        f, lat = self.f, self.lat
        r, c = _overlapped(fp, lat.base, f.L.shape[-1])                    # (Q, 4, h, w)
        like = rates[:, y]                                                 # (K, h, w): p(y_c | class)
        wq = lat.w[:, :, None, None]
        part = wq * np.einsum("kqahw,khw->qahw", f.probs[:, r, c], like)   # share of p(y_c) from each overlapped cell
        pred = part.sum(axis=1)                                            # (Q, h, w)
        logq = self._log_prior_q() + np.log(np.clip(pred, EPS, 1.0)).sum(axis=(1, 2))
        ll = float(logsumexp(logq))
        post = np.exp(logq - ll)

        # messages reading -> overlapped cell, per class against EMPTY, for the offsets that matter
        keep = np.flatnonzero(post > 1e-6)
        nq = keep.size
        msg = np.log(np.clip(wq[keep][None] * like[:, None, None] + (pred[keep][:, None] - part[keep])[None], EPS, 1.0))
        msg -= msg[EMPTY].copy()                                           # (K, nq, 4, h, w)
        r0, r1, c0, c1 = r.min(), r.max() + 1, c.min(), c.max() + 1
        h, w = r1 - r0, c1 - c0
        idx = (np.arange(nq)[:, None, None, None] * h * w + (r[keep] - r0) * w + (c[keep] - c0)).ravel()
        full = np.zeros((1 + len(f.cls), nq, h, w))                        # log-odds against EMPTY, per offset
        for i, k in enumerate(f.cls):
            full[i + 1] = f.L[i, r0:r1, c0:c1] + np.bincount(idx, msg[k].ravel(), minlength=nq * h * w).reshape(nq, h, w)
        e = np.exp(full - full.max(axis=0))
        p = np.einsum("q,kqrc->krc", post[keep] / post[keep].sum(), e / e.sum(axis=0))
        logp = np.maximum(np.log(np.maximum(p, 1e-300)), LOG_FLOOR)        # same floor as v1.x
        logp -= logsumexp(logp, axis=0)
        f.L[:, r0:r1, c0:c1] = logp[1:] - logp[0]

        if self.drift is not None:
            m = self.drift.shape[0]
            prior_e = lat.jit @ self.drift @ lat.jit.T
            ratio = (post.reshape(m, m) / np.maximum(prior_e, 1e-300))
            self.drift = self.drift * (lat.jit.T @ ratio @ lat.jit)
            self.drift /= self.drift.sum()
        return ll


@dataclass
class OffsetTest(MultiModelTest):
    """``MultiModelTest`` with the offset of every look integrated out under both hypotheses."""
    theta: np.ndarray = None

    @classmethod
    def wrap(cls, test: MultiModelTest, theta: np.ndarray, model: OffsetModel, cell_m: float,
             dt_s: float) -> OffsetTest:
        if not isinstance(test.h1, CategoricalFilter):
            raise ValueError("the offset model is implemented for the cell-level H1 only")
        lat = _Lattice(model, cell_m, dt_s)
        theta = np.asarray(theta, float)
        assert theta.shape == (K_CLASSES,)
        return cls(OffsetFilter(test.h1, lat), OffsetFilter(test.h0, lat), test.llr, test.alert, test.clear,
                   np.stack([1 - theta, theta], axis=1))

    def tick(self) -> None:
        self.h1.tick()
        self.h0.tick()

    def update(self, fp, z: np.ndarray) -> float:
        y = z.astype(np.intp)
        self.llr += self.h1.assimilate(fp, y, self.theta) - self.h0.assimilate(fp, y, self.theta)
        return self.llr

    def update_close(self, fp, y: np.ndarray, close_lik: np.ndarray) -> float:
        lik = np.asarray(close_lik, float)
        y = y.astype(np.intp)
        self.llr += self.h1.assimilate(fp, y, lik) - self.h0.assimilate(fp, y, lik)
        return self.llr


__all__ = ["GeorefError", "OffsetFilter", "OffsetModel", "OffsetProcess", "OffsetTest", "bilinear",
           "displaced_rates", "sample_outcomes"]
