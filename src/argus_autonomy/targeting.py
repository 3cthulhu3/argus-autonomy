"""v2.3: letting the filter choose where the drone looks (docs/design/v2.3-targeted-observation.md).

Every arm runs the joint filter (JE) of v2.1 with identical prior draws. Arms differ only in how
the drone's planned position is chosen at each tracking cycle:

  B  fixed      the candidate nearest bearing 37 deg + 100 deg * k (v2.1's sequence)
  R  random     uniform among the candidates
  H  head       largest ensemble-mean local rate of spread at the candidate
  T  targeted   largest predicted reduction of the +30 min forecast variance (ETKF, Bishop et al. 2001)

Planning uses only the arm's own forecast ensemble, never the truth: candidates lie on the zero
contour of the ensemble-mean signed distance, at C bearings about the centroid of its interior.
The drone flies to the planned point and observes from the nearest point of the true front
(``assimilation.observe_at``).

The predicted variance reduction of a candidate c with observation anomalies Y_c (n_y x K, scaled
by 1/sqrt(K-1)) and error variances r is

    dV_c = A_cell * trace( Z S^T (I + S S^T)^-1 S Z^T ),   S = R^-1/2 Y_c,

with Z the anomalies of the indicators 1[psi_k(t+30) < 0] (n^2 x K, scaled the same way). It is
the Kalman variance reduction C_zy (C_yy + R)^-1 C_yz written in ensemble space. Computed through
the K x K Gram matrix Z^T Z. Stated in the design doc and not hidden here: the selector uses
unlocalised covariances and treats the indicator as linear in the anomalies, whereas the
analysis localises front cells; E60 tests whether the ranking survives this.
"""

from __future__ import annotations

import time

import numpy as np

from .assimilation import (
    METHODS, DroneConfig, Ensemble, ExperimentConfig, Obs, _score_issue, analysis, frp_density_log, make_world,
    observe, observe_at, prior_ensemble, random_walk,
)
from .levelset import FrontConfig, FrontModel, Landscape, cell_xy, front_points, sample

ARMS = ("B", "R", "H", "T")
TIE_REL = 0.01          # scores within 1 % of the best: the arm takes B's look (design doc §4)
MATTER_COVER = 0.95     # a cycle matters if its worst look sees less than this share of the true front
MIN_MATTER_CYCLES = 3   # a scenario is eligible with at least this many cycles that matter (§5.1)
START_DEG = 37.0
STEP_DEG = 100.0
TARGET_LEAD_MIN = 30.0


# --------------------------------------------------------------------------- planning geometry
class NoPlannedFire(ValueError):
    """No usable planned front this cycle (design doc §12, deviation D1)."""


def plan_geometry(ens: Ensemble, fc: FrontConfig):
    """Planned front (points on the zero contour of the mean psi over the members that still burn)
    and its centroid.

    Members whose fire has gone out carry psi >> 0 everywhere; one of them makes the plain mean
    positive everywhere (held-out seed 23128). They say nothing about where the front is, so they
    are left out. With every member burning this is exactly the ensemble mean of revision 3.
    """
    k = ens.psi.shape[0]
    burning = (ens.psi < 0).reshape(k, -1).any(axis=1)
    if not burning.any():
        raise NoPlannedFire("no member burns")
    psibar = ens.psi[burning].mean(axis=0) if not burning.all() else ens.psi.mean(axis=0)
    pts = front_points(psibar, fc)
    x, y = cell_xy(fc)
    inside = psibar < 0
    if not inside.any() or len(pts) == 0:
        raise NoPlannedFire("mean over burning members is empty")
    return pts, np.array([x[inside].mean(), y[inside].mean()])


def candidates(pts: np.ndarray, centre: np.ndarray, n_cand: int, start_deg: float = START_DEG):
    """C bearings equally spaced about the centre; each mapped to the planned front point nearest
    that bearing. Returns (bearings_rad (C,), points (C, 2))."""
    bear = np.radians(start_deg) + 2 * np.pi * np.arange(n_cand) / n_cand
    ang = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    j = [int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - b)))))) for b in bear]
    return bear, pts[j]


def _wrap(a):
    return np.angle(np.exp(1j * np.asarray(a, float)))


# --------------------------------------------------------------------------- eligibility (truth only)
def worst_look_cover(psi_true: np.ndarray, fc: FrontConfig, footprint_m: float) -> float:
    """Minimum, over drone positions on the true front, of the share of true front points within
    the footprint. 1.0 means every look sees the whole front."""
    p = front_points(psi_true, fc)
    if len(p) == 0:
        return 1.0
    d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
    return float((d <= footprint_m).mean(axis=1).min())


def eligibility(world, times, d: DroneConfig) -> dict:
    """Per-cycle worst-look cover, the number of cycles that matter, and the eligibility flag."""
    cover = [worst_look_cover(world.truth[round(float(t), 6)], world.cfg.front, d.footprint_m) for t in times]
    n = int(sum(c < MATTER_COVER for c in cover))
    return {"cover": cover, "n_matter": n, "eligible": n >= MIN_MATTER_CYCLES}


def pick(scores: np.ndarray, fallback: int) -> tuple[int, bool]:
    """argmax of the scores, or ``fallback`` if they tie within TIE_REL of the best."""
    s = np.asarray(scores, float)
    top = float(s.max())
    if top <= 0 or (top - float(s.min())) < TIE_REL * abs(top):
        return int(fallback), True
    return int(np.argmax(s)), False


# --------------------------------------------------------------------------- selectors
def choose_fixed(bear: np.ndarray, k_obs: int) -> int:
    target = np.radians(START_DEG) + k_obs * np.radians(STEP_DEG)
    return int(np.argmin(np.abs(_wrap(bear - target))))


def choose_head(ens: Ensemble, model: FrontModel, cand: np.ndarray) -> tuple[int, np.ndarray]:
    """Largest ensemble-mean local front speed (m/min) at the candidate cells."""
    fc = model.cfg
    v = model.normal_speed(ens.psi, ens.inputs())                 # (K, n, n)
    r = np.clip(np.round(-cand[:, 1] / fc.cell_m).astype(int), 0, fc.n - 1)
    c = np.clip(np.round(cand[:, 0] / fc.cell_m).astype(int), 0, fc.n - 1)
    score = v[:, r, c].mean(axis=0)
    return int(np.argmax(score)), score


def hypothetical_obs(pts: np.ndarray, at: np.ndarray, t: float, d: DroneConfig) -> Obs:
    """An observation with the structure of a real one, placed on the planned front."""
    sel = pts[np.hypot(pts[:, 0] - at[0], pts[:, 1] - at[1]) <= d.footprint_m]
    if len(sel) > d.max_points:
        sel = sel[np.linspace(0, len(sel) - 1, d.max_points).round().astype(int)]
    if len(sel) == 0:
        sel = at[None, :]
    return Obs(t, sel, np.zeros(2), 0.0, at, None)


def variance_reduction(z: np.ndarray, y: np.ndarray, r_diag: np.ndarray) -> float:
    """trace( Z S^T (I + S S^T)^-1 S Z^T ) for anomalies Z (n_z, K), Y (n_y, K), both already
    scaled by 1/sqrt(K-1), and observation error variances r_diag (n_y,)."""
    s = y / np.sqrt(r_diag)[:, None]
    g = z.T @ z                                                    # (K, K)
    m = np.eye(len(r_diag)) + s @ s.T
    return float(np.trace(np.linalg.solve(m, s @ g @ s.T)))


def choose_targeted(ens: Ensemble, model: FrontModel, land: Landscape, pts: np.ndarray, cand: np.ndarray,
                    t: float, d: DroneConfig, r_perim: float, r_wind: float, r_frp: float,
                    lead: float = TARGET_LEAD_MIN) -> tuple[int, np.ndarray, np.ndarray]:
    """argmax_c dV_c. Returns (index, dV (C,) in m^2, the +lead forecast probability field)."""
    fc = land.cfg
    k = ens.psi.shape[0]
    f_psi = model.advance(ens.psi, ens.inputs(), lead)
    ind = (f_psi < 0).reshape(k, -1).astype(float)
    z = (ind - ind.mean(axis=0)).T / np.sqrt(k - 1)                # (n^2, K)
    i_b = FrontModel(land).intensity(ens.psi, ens.inputs())
    dv = np.empty(len(cand))
    for ci, at in enumerate(cand):
        h = hypothetical_obs(pts, at, t, d)
        hx = np.concatenate([sample(ens.psi, h.pts, fc), ens.wind,
                             frp_density_log(ens.psi, i_b, at, fc, d.footprint_m, d.chi_r_model)[:, None]], axis=1)
        y = (hx - hx.mean(axis=0)).T / np.sqrt(k - 1)
        r_diag = np.r_[np.full(len(h.pts), r_perim ** 2), r_wind ** 2, r_wind ** 2, r_frp ** 2]
        dv[ci] = variance_reduction(z, y, r_diag) * fc.cell_m ** 2
    return int(np.argmax(dv)), dv, ind.mean(axis=0).reshape(fc.n, fc.n)


# --------------------------------------------------------------------------- one scenario
def run_scenario_planned(cfg: ExperimentConfig, seed: int, arms=ARMS, n_cand: int = 8,
                         e60: bool = False) -> dict:
    """Truth, drone and one JE forecaster per arm on one seed. Returns a flat record.

    Shared across arms (paired): the world, the initial map (v2.1's stream (seed, 1)), the prior
    draws (seed, 2), the filter's stream (seed, 3, 2) and the observation noise, one stream per
    (seed, 1, cycle). Records use the arm letter as the method tag, e.g. ``T@30+30:sse_m2``.
    ``e60``: for arm T, assimilate every candidate in turn at every cycle (on copies) and record
    the realised error reduction of its +30 min forecast (design doc §8, E60).
    """
    t_end = max(cfg.issue_min) + max(cfg.leads_min)
    world = make_world(cfg.world, seed, t_end)
    d, f = cfg.drone, cfg.filt
    times = np.arange(d.t_alert_min + d.obs_every_min, d.t_last_obs_min + 1e-9, d.obs_every_min)
    init = observe(world, d.t_alert_min, 0, d, np.random.default_rng((seed, 1)), full=True)
    land = world.land_model
    model = FrontModel(land)
    fc = cfg.world.front
    el = eligibility(world, times, d)
    rec = {"seed": seed, "wind_ms": float(np.hypot(*world.wind_mean)), "m1h": world.m_mean,
           "shift": world.shift_t is not None, "chi_r": world.chi_r, "n_cand": n_cand,
           "cover": el["cover"], "n_matter": el["n_matter"], "eligible": el["eligible"]}
    checkpoints = sorted(set(times.tolist()) | set(cfg.issue_min))
    for arm in arms:
        t_wall = time.perf_counter()
        ens = prior_ensemble(world, init, f, np.random.default_rng((seed, 2)))
        rng_f = np.random.default_rng((seed, 3, METHODS.index("JE")))
        rng_r = np.random.default_rng((seed, 5))
        t = d.t_alert_min
        last_bear, cycle, last_geom = None, 0, None
        for tc in checkpoints:
            ens.psi = model.advance(ens.psi, ens.inputs(), tc - t)
            random_walk(ens, f, tc - t, rng_f)
            t = tc
            if tc in times:
                cycle += 1
                n_out = int((~(ens.psi < 0).reshape(len(ens.psi), -1).any(axis=1)).sum())
                try:
                    pts, centre = plan_geometry(ens, fc)
                    fallback = False
                except NoPlannedFire:
                    if last_geom is None:
                        raise
                    pts, centre = last_geom
                    fallback = True
                last_geom = (pts, centre)
                rec[f"{arm}@{int(tc)}:n_out"] = n_out
                rec[f"{arm}@{int(tc)}:plan_fallback"] = fallback
                bear, cand = candidates(pts, centre, n_cand)
                b_ci = choose_fixed(bear, cycle)
                tie = False
                if arm == "B":
                    ci = b_ci
                elif arm == "R":
                    ci = int(rng_r.integers(n_cand))
                elif arm == "H":
                    _, score = choose_head(ens, model, cand)
                    ci, tie = pick(score, b_ci)
                else:
                    _, dv, _ = choose_targeted(ens, model, land, pts, cand, tc, d, f.r_perim_m, f.r_wind_ms,
                                               f.r_frp_log)
                    ci, tie = pick(dv, b_ci)
                    rec[f"T@{int(tc)}:dv_m2"] = dv.tolist()
                    if e60 and el["cover"][cycle - 1] < MATTER_COVER:
                        rec[f"T@{int(tc)}:e60_realised_m2"] = _e60_realised(
                            ens, cand, world, tc, d, f, land, model, seed, cycle).tolist()
                obs = observe_at(world, tc, cand[ci], d, np.random.default_rng((seed, 1, cycle)))
                radius = float(np.median(np.hypot(pts[:, 0] - centre[0], pts[:, 1] - centre[1])))
                rec[f"{arm}@{int(tc)}:cand"] = ci
                rec[f"{arm}@{int(tc)}:bearing_deg"] = float(np.degrees(bear[ci]) % 360)
                rec[f"{arm}@{int(tc)}:arc_m"] = (float(abs(_wrap(bear[ci] - last_bear)) * radius)
                                                if last_bear is not None else 0.0)
                rec[f"{arm}@{int(tc)}:n_pts"] = len(obs.pts)
                rec[f"{arm}@{int(tc)}:tie"] = tie
                last_bear = bear[ci]
                ens = analysis(ens, obs, land, d, f, update_inputs=True, rng=rng_f)
            if tc in cfg.issue_min:
                _score_issue(rec, arm, tc, ens, model, world, cfg)
        rec[f"{arm}:sec"] = time.perf_counter() - t_wall
    return rec


def _e60_realised(ens: Ensemble, cand: np.ndarray, world, tc: float, d, f, land, model, seed: int,
                  cycle: int, lead: float = TARGET_LEAD_MIN) -> np.ndarray:
    """Summed squared error (m^2) at tc + lead without analysis, minus that after assimilating each
    candidate's real observation. Diagnostic only: works on copies, the arm continues unchanged."""
    fc = land.cfg
    truth = world.truth[round(tc + lead, 6)] < 0

    def sse(e):
        p = (model.advance(e.psi, e.inputs(), lead) < 0).mean(axis=0)
        return float(((p - truth) ** 2).sum() * fc.cell_m ** 2)

    base = sse(ens)
    out = np.empty(len(cand))
    for ci, at in enumerate(cand):
        obs = observe_at(world, tc, at, d, np.random.default_rng((seed, 1, cycle)))
        # common random numbers: every candidate's analysis uses the same perturbation stream, so the
        # differences between candidates are not dominated by the stochastic EnKF's own noise
        e = analysis(ens.copy(), obs, land, d, f, update_inputs=True, rng=np.random.default_rng((seed, 7, cycle)))
        out[ci] = base - sse(e)
    return out


__all__ = ["ARMS", "MATTER_COVER", "MIN_MATTER_CYCLES", "TIE_REL", "candidates", "eligibility", "pick",
           "worst_look_cover", "choose_fixed", "choose_head", "choose_targeted", "hypothetical_obs",
           "plan_geometry", "run_scenario_planned", "variance_reduction"]
