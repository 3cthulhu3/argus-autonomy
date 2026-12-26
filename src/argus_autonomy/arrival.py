"""When does the fire arrive here? A forecast learned from the fire's own mapped history.

Input is what a drone already in the air can deliver: a few georeferenced maps of the ground
burned so far. No wind, fuel or terrain is used.

Definitions
  d_j(x)   distance (m) from a cell x that is unburned at map j to the ground burned at map j.
  r        required rate: d_j(x) / (minutes until the later map), in m/min.
  g(r)     share of cells with required rate r that did burn by the later map, over past intervals.
  age      maps since the nearest burned cell burned: <= 1 (moving front), 2-3, > 3 (stalled front).

Postulate (not derived; it is what the evaluation tests): the share g(r) seen over the past
intervals holds for the next horizon H, so  P(x burns within H) = g(d(x) / H).

Consequence: with r_p = the largest rate at which g is still >= p, the ground that burns within H
with probability >= p is exactly the ground closer than r_p * H to the fire. The forecast IS a
buffer, and r_p is the speed at which it must grow. ``Curves.buffer_speed`` returns it.

Baselines ``dist`` (one curve) and ``age`` (one curve per front age, shrunk towards the pooled
one) are those of the 2026-12-22 exploration; "age beats dist" is the only claim about them that
held on burns whose forecasts had not been looked at.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

BIN_M_MIN = 0.5          # width of the rate bins
MAX_RATE = 60.0          # m/min; slower than this is resolved, anything faster is the last bin
DECAY = 0.8              # weight of an interval one map older
SHRINK_CELLS = 20.0      # weight, in cells, of the pooled curve in each age curve
AGE_EDGES = (1, 3)       # age <= 1, 2..3, > 3
N_BINS = int(MAX_RATE / BIN_M_MIN) + 1


@dataclass(frozen=True)
class FireMaps:
    """Burned-ground maps, oldest first. ``burned`` is (T, n, m) and must not shrink with time.

    ``unknown[j]`` marks cells whose burning between map j-1 and j must not teach the forecast
    (for example newly lit ignition lines); all False when nothing of the kind is known.
    """
    burned: np.ndarray
    t_min: np.ndarray
    cell_m: float
    valid: np.ndarray
    unknown: np.ndarray

    def __post_init__(self):
        b = self.burned
        if b.ndim != 3 or b.dtype != bool or len(self.t_min) != len(b):
            raise ValueError("burned must be a boolean (T, n, m) stack with one time per map")
        if (b[:-1] & ~b[1:]).any():
            raise ValueError("burned ground cannot become unburned: accumulate the maps first")
        if not (np.diff(self.t_min) > 0).all():
            raise ValueError("map times must increase")
        if self.valid.shape != b.shape[1:] or self.unknown.shape != b.shape:
            raise ValueError("valid must be (n, m) and unknown (T, n, m)")

    @classmethod
    def build(cls, burned, t_min, cell_m, valid=None, unknown=None) -> FireMaps:
        burned = np.logical_or.accumulate(np.asarray(burned, bool), axis=0)
        return cls(burned, np.asarray(t_min, float), float(cell_m),
                   np.ones(burned.shape[1:], bool) if valid is None else np.asarray(valid, bool),
                   np.zeros(burned.shape, bool) if unknown is None else np.asarray(unknown, bool))


def front_geometry(maps: FireMaps, j: int) -> tuple[np.ndarray, np.ndarray]:
    """(distance in m to the ground burned at map j, age class 0/1/2 of the nearest burned cell)."""
    b = maps.burned[j]
    if not b.any():
        raise ValueError(f"nothing has burned at map {j}")
    d, (ir, ic) = distance_transform_edt(~b, return_indices=True)
    first = np.argmax(maps.burned[: j + 1], axis=0)               # map at which each burned cell burned
    age = j - first[ir, ic]
    return d * maps.cell_m, np.digitize(age, AGE_EDGES, right=True)


def _monotone(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Weighted non-increasing least-squares fit of k/n (pool adjacent violators); empty bins inherit."""
    out = np.zeros(len(n))
    blocks: list[list[float]] = []                                # [hits, weight, length]
    for ki, ni in zip(k, n):
        blocks.append([ki, ni, 1])
        while len(blocks) > 1 and blocks[-2][0] * blocks[-1][1] <= blocks[-1][0] * blocks[-2][1]:
            a = blocks.pop()
            blocks[-1] = [blocks[-1][0] + a[0], blocks[-1][1] + a[1], blocks[-1][2] + a[2]]
    i = 0
    for hits, wt, ln in blocks:
        out[i:i + int(ln)] = hits / wt if wt > 0 else 0.0
        i += int(ln)
    return out


@dataclass(frozen=True)
class Curves:
    """g(r) per age class, shape (3, N_BINS); identical rows for the pooled method."""
    g: np.ndarray
    cells: np.ndarray            # weighted number of cells behind each curve

    def probability(self, d_m: np.ndarray, age: np.ndarray, horizon_min: float) -> np.ndarray:
        r = np.minimum((d_m / horizon_min / BIN_M_MIN).astype(int), N_BINS - 1)
        return self.g[age, r]

    def buffer_speed(self, p: float) -> np.ndarray:
        """r_p per age class (m/min): ground closer than r_p * H burns within H with probability >= p."""
        return (self.g >= p).sum(axis=1) * BIN_M_MIN


def learn(maps: FireMaps, k: int, method: str) -> Curves:
    """Curves from the intervals (j, j+1], j + 1 <= k. Uses nothing newer than map k."""
    if method not in ("dist", "age"):
        raise ValueError(f"unknown method {method!r}")
    if k < 1:
        raise ValueError("at least two maps are needed to learn from")
    hits, tot = np.zeros((3, N_BINS)), np.zeros((3, N_BINS))
    for j in range(k):
        if not maps.burned[j].any():
            continue
        d, age = front_geometry(maps, j)
        use = maps.valid & ~maps.burned[j] & ~maps.unknown[j + 1]
        r = np.minimum((d / (maps.t_min[j + 1] - maps.t_min[j]) / BIN_M_MIN).astype(int), N_BINS - 1)
        w = DECAY ** (k - 1 - j)
        idx = (age * N_BINS + r)[use]
        tot += w * np.bincount(idx, minlength=3 * N_BINS).reshape(3, N_BINS)
        hits += w * np.bincount(idx, maps.burned[j + 1][use], minlength=3 * N_BINS).reshape(3, N_BINS)
    if tot.sum() == 0:
        raise ValueError("no earlier interval to learn from")
    pooled = _monotone(hits.sum(0), tot.sum(0))
    if method == "dist":
        return Curves(np.repeat(pooled[None], 3, axis=0), np.full(3, tot.sum()))
    g = np.stack([_monotone(hits[a] + SHRINK_CELLS * pooled, tot[a] + SHRINK_CELLS) for a in range(3)])
    return Curves(g, tot.sum(axis=1))


def forecast(maps: FireMaps, k: int, horizon_min: float, method: str) -> np.ndarray:
    """P(burned by t_k + horizon) per cell, from maps 0..k; 1 on burned ground."""
    if horizon_min <= 0:
        raise ValueError("the horizon must be positive")
    d, age = front_geometry(maps, k)
    p = learn(maps, k, method).probability(d, age, horizon_min)
    return np.where(maps.burned[k], 1.0, p)


__all__ = ["Curves", "FireMaps", "forecast", "front_geometry", "learn"]
