"""v2.4-wasp: the v2.1 assimilation against airborne fire-front maps (RxCADRE 2012 large burns).

Design: docs/design/v2.4-real.md, sections 6 onwards (draft until frozen before the held-out runs).
Data: data/wasp/wasp_<burn>.npz, made by experiments/wasp_prepare.py from the public USDA Forest
Service archives cited in data/wasp/README.md.

Usage (the frozen held-out runs; screening used --burns L2G):
  python experiments/v24_wasp.py run --burns L1G L2F --methods DI PI EX PE --out results/v24w_heldout.jsonl
  python experiments/v24_wasp.py run --burns L1G L2F --methods OL SO JE --out results/v24w_heldout_sec.jsonl
  python experiments/v24_wasp.py report results/v24w_heldout.jsonl results/v24w_heldout_sec.jsonl

Timing is by WASP pass: the truth exists only at pass times. t0 is the first pass at which >= 2 ha of
the evaluation mask has burned. Analyses and issue times are at every pass after t0; a lead of L passes
is verified at pass k + L, and its length in minutes is the actual pass interval.

Primary forecasters (paired prior draws). Every forecast starts from the observed burned set at the
issue pass: with a full fire map every ~4 min the state is observed, and the screening on L2G showed
that EnKF state cycling cannot track it (docs/design/v2.4-real.md, section 7).
  DI  physics, prior inputs (direct insertion of the observed state, no assimilation)
  PI  physics, inputs estimated by the EnKF: at every pass each member is advanced from the observed
      state of the previous pass with its own inputs (and the ignitions lit in between), and the inputs
      alone are updated against the observed front points
  EX  extrapolation (no physics): each front point keeps the normal speed it showed over the
      last pass interval, counting only spread (newly lit ignition lines move with speed 0)
  PE  persistence: the front does not move
Secondary (reported, not tested): the drafted v2.1 cycling forecasters
  OL  prior inputs, state cycled from t0 with ignitions inserted
  SO  EnKF update of the cycled front
  JE  EnKF update of the cycled front and the inputs

Known ignitions are forcing: every point of the ATV ignition tracks lit after t0 is inserted into every
member (OL included) at its time, to the resolution of the integration sub-step (<= 60 s), as
psi = min(psi, distance to the lit cells). Ignitions lit after the issue time are not given to any
forecaster; what they burn is excluded from scoring (rule EXCL below).

EXCL (scoring exclusion of fire the forecaster cannot know about):
  lineage (primary)  every newly burned cell at pass k gets a root pass: k if it lies nearer to an
                     ignition point lit in (t_{k-1}, t_k] than to the burned set at k - 1 (it is newly
                     lit), else the root pass of the nearest cell of that burned set (it is spread).
                     At issue pass k, cells whose root pass is after k are excluded: they were lit, or
                     spread from fire that was lit, after the issue time.
  draft              only the newly lit cells of passes in (k, k + L] are excluded (the WASP protocol
                     draft, section 3); spread from them is scored. Kept as a sensitivity.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label
from scipy.spatial.distance import directed_hausdorff

import argus_autonomy.assimilation as asm
from argus_autonomy.assimilation import DroneConfig, Ensemble, FilterConfig, Obs, _bound, analysis, random_walk
from argus_autonomy.levelset import FrontConfig, FrontModel, Landscape, reinit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v24_real import block_bootstrap_median  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "wasp"
BURN_ID = {"L2G": 12, "L1G": 11, "L2F": 13}
CELL = 6.0
SIGMA_M = 5.5               # front-point error: orthorectification RMSE 3.6-5.2 m with cell quantisation
EDGE_DROP_M = 6.0           # front points this close to the polygon edge are not observations
MAX_POINTS = 40
LEADS = (1, 2, 3)           # passes; primary 3 (rule R4 on the screening burn's truth)
PRIMARY_LEAD = 3
MIN_NEW_CELLS = 10          # issue times with less scored new area than this (0.036 ha) are excluded
INIT_SD_M, INIT_CORR_M = 5.5, 30.0
SUBSTEP_S = 60.0            # ignition insertion resolution during cycling
M_PRIOR = 0.08
# ROS factor bounds: the v2.1 twin used log alpha in [-1, 1]; on L2G the PI estimate sat at the upper bound
# during ignition, so the bound is widened to [-1.5, 1.5] (alpha 0.22-4.5) for real data (screening revision R6)
asm.LA_BOUNDS = (-1.5, 1.5)
ACTIVE_ADV_M = 3 * SIGMA_M  # a pass interval is active if the p90 spread advance over it is >= 3 sigma
INFERRED_RUNS = {"L1G": 4}  # ignition run whose point times were inferred from WASP (wasp_prepare.py)
SECONDARY_LOC_M = 120.0     # localisation of the secondary cycling forecasters (the only one with JE passing E70 on L2G)
PRIMARY = ("DI", "PI", "EX", "PE")
SECONDARY = ("OL", "SO", "JE")
METHODS = PRIMARY + SECONDARY
# 6 m cells: levelset puts cell (r, c) at east = 6c, north = -6r; wasp_prepare's local coordinates put
# its centre at east = 6(c + 0.5), north = -6(r + 0.5). Model = local + SHIFT.
SHIFT = np.array([-CELL / 2, CELL / 2])


# --------------------------------------------------------------------------- data
@dataclass
class Burn:
    name: str
    arr: np.ndarray          # arrival pass index (median of sub-pixels, may be k + 0.5); nan unseen, inf never
    tod: np.ndarray          # pass times (s of day, UTC)
    k0: int
    mask: np.ndarray
    seen: np.ndarray
    edge: np.ndarray         # distance of each cell centre to the polygon boundary (m)
    root: np.ndarray         # lineage root pass per cell (-1: never burned or unseen)
    lit_pass: np.ndarray     # pass at which a cell is newly lit by ignition (-1: never)
    ign_xy: np.ndarray       # model coordinates
    ign_t: np.ndarray
    fc: FrontConfig
    land: Landscape
    wind_prior: tuple
    wind_during: tuple
    fuel: int
    poly: np.ndarray
    active: np.ndarray       # per pass: p90 spread advance over (k-1, k] >= ACTIVE_ADV_M
    adv90: np.ndarray        # per pass: that p90 (m)

    def burned(self, k: int) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return binary_fill_holes(self.arr <= k) & self.seen


def _edge_distance(P: np.ndarray, E: np.ndarray, N: np.ndarray) -> np.ndarray:
    d = np.full(E.shape, np.inf)
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]
        v = b - a
        t = np.clip(((E - a[0]) * v[0] + (N - a[1]) * v[1]) / max(v @ v, 1e-12), 0, 1)
        d = np.minimum(d, np.hypot(E - (a[0] + t * v[0]), N - (a[1] + t * v[1])))
    return d


def _rc(xy: np.ndarray, n: int):
    """Model coordinates -> nearest cell indices (clipped)."""
    c = np.clip(np.round(xy[:, 0] / CELL).astype(int), 0, n - 1)
    r = np.clip(np.round(-xy[:, 1] / CELL).astype(int), 0, n - 1)
    return r, c


def lineage(arr, seen, tod, ign_rc, ign_t):
    """Root pass and newly-lit pass per cell (see EXCL in the module docstring)."""
    n = arr.shape[0]
    root = np.full((n, n), -1, int)
    lit = np.full((n, n), -1, int)
    prev = np.zeros((n, n), bool)
    for k in range(len(tod)):
        with np.errstate(invalid="ignore"):
            cur = binary_fill_holes(arr <= k) & seen
        new = cur & ~prev
        if new.any():
            t_lo = tod[k - 1] if k > 0 else -np.inf
            sel = (ign_t > t_lo) & (ign_t <= tod[k])
            if sel.any():
                pts = np.zeros((n, n), bool)
                pts[ign_rc[0][sel], ign_rc[1][sel]] = True
                d_ign = distance_transform_edt(~pts)
            else:
                d_ign = np.full((n, n), np.inf)
            if prev.any():
                d_prev, (ir, ic) = distance_transform_edt(~prev, return_indices=True)
            else:
                d_prev, ir, ic = np.full((n, n), np.inf), None, None
            is_lit = new & (d_ign < d_prev)
            is_spread = new & ~is_lit & np.isfinite(d_prev)
            root[is_lit] = k
            lit[is_lit] = k
            if is_spread.any():
                root[is_spread] = root[ir[is_spread], ic[is_spread]]
            orphan = new & ~is_lit & ~is_spread          # first burned cells with no lit point near
            root[orphan] = k
        prev = cur
    return root, lit


def load_burn(name: str, thr: str = "18") -> Burn:
    d = np.load(DATA / f"wasp_{name}.npz")
    n = int(d["n"])
    arr = d[f"arr{thr}"].astype(float)
    seen = d["seen"].astype(bool)
    mask = d["mask"].astype(bool)
    tod = d["tod"].astype(float)
    ign_xy = d["ign_xy"] + SHIFT
    ign_t = d["ign_t"].astype(float)
    ign_run = d["ign_run"].astype(float)
    ok = np.isfinite(ign_t)
    if name in INFERRED_RUNS:      # times inferred from WASP: keep only those inside the GPS-timed runs' window
        gps = ok & (ign_run != INFERRED_RUNS[name])
        lo, hi = ign_t[gps].min(), ign_t[gps].max()
        ok &= (ign_run != INFERRED_RUNS[name]) | ((ign_t >= lo) & (ign_t <= hi))
    ign_xy, ign_t = ign_xy[ok], ign_t[ok]
    P = d["polygon"] + SHIFT
    rr, cc = np.indices((n, n), dtype=float)
    E, N = cc * CELL, -rr * CELL
    inside = MPath(P).contains_points(np.c_[E.ravel(), N.ravel()]).reshape(n, n)
    edge = _edge_distance(P, E, N)
    fuel = int(d["fuel"])
    fc = FrontConfig(n=n, cell_m=CELL, cfl=0.8, max_dt_min=0.25, reinit_every=20, ign_radius_m=0.0)
    land = Landscape(np.where(inside, fuel, 0), d["elev"].astype(float), fc)
    ign_rc = _rc(ign_xy, n)
    root, lit = lineage(arr, seen, tod, ign_rc, ign_t)
    adv90 = np.zeros(len(tod))
    prev = None
    for k in range(len(tod)):
        with np.errstate(invalid="ignore"):
            cur = binary_fill_holes(arr <= k) & seen
        if prev is not None and prev.any():
            sp = cur & ~prev & (lit != k) & mask
            if sp.sum() >= 10:
                adv90[k] = np.percentile(distance_transform_edt(~prev)[sp] * CELL, 90)
        prev = cur
    return Burn(name, arr, tod, int(d["k0"]), mask, seen, edge, root, lit, ign_xy, ign_t, fc, land,
                tuple(float(v) for v in d["wind_prior"]), tuple(float(v) for v in d["wind_during"]), fuel, P,
                adv90 >= ACTIVE_ADV_M, adv90)


# --------------------------------------------------------------------------- geometry helpers
def sdf(burned: np.ndarray) -> np.ndarray:
    """Signed distance (m), negative inside, zero level on cell faces."""
    if not burned.any():
        return np.full(burned.shape, 1e6)
    d_out = distance_transform_edt(~burned) * CELL
    d_in = distance_transform_edt(burned) * CELL
    return np.where(burned, -(d_in - CELL / 2), d_out - CELL / 2)


def ignition_psi(b: Burn, t_lo: float, t_hi: float):
    """psi of the ignition points lit in (t_lo, t_hi] (None if there are none)."""
    sel = (b.ign_t > t_lo) & (b.ign_t <= t_hi)
    if not sel.any():
        return None
    pts = np.zeros((b.fc.n, b.fc.n), bool)
    r, c = _rc(b.ign_xy[sel], b.fc.n)
    pts[r, c] = True
    return sdf(pts)


# --------------------------------------------------------------------------- observations
def front_obs(b: Burn, k: int) -> Obs:
    """Front points at pass k: faces between burned and unburned cells of M, away from the polygon edge.
    At most MAX_POINTS, shared among the burned components in proportion to their front length and,
    within a component, evenly spaced by angle about its centroid."""
    Bk = b.burned(k)
    B = Bk & b.mask
    U = ~Bk & b.mask
    n = b.fc.n
    lab, _ = label(B, structure=np.ones((3, 3)))
    pts, comp = [], []
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = np.roll(U, (-dr, -dc), axis=(0, 1))
        r, c = np.where(B & nb)
        ok = (r + dr >= 0) & (r + dr < n) & (c + dc >= 0) & (c + dc < n) & (b.edge[r, c] >= EDGE_DROP_M)
        r, c = r[ok], c[ok]
        pts.append(np.c_[(c + 0.5 * dc) * CELL, -(r + 0.5 * dr) * CELL])
        comp.append(lab[r, c])
    pts, comp = np.concatenate(pts), np.concatenate(comp)
    if len(pts) == 0:
        return Obs(b.tod[k], np.zeros((0, 2)), None, None, None, None, np.zeros(0))
    ids, counts = np.unique(comp, return_counts=True)
    alloc = np.floor(MAX_POINTS * counts / counts.sum()).astype(int)
    for i in np.argsort(-(MAX_POINTS * counts / counts.sum() - alloc))[:MAX_POINTS - alloc.sum()]:
        alloc[i] += 1
    sel = []
    for cid, m in zip(ids, alloc):
        if m == 0:
            continue
        q = pts[comp == cid]
        cen = q.mean(0)
        q = q[np.argsort(np.arctan2(q[:, 1] - cen[1], q[:, 0] - cen[0]))]
        j = np.unique(np.linspace(0, len(q) - 1, min(m, len(q))).round().astype(int))
        sel.append(q[j])
    pts = np.concatenate(sel)
    return Obs(b.tod[k], pts, None, None, None, None, np.full(len(pts), SIGMA_M))


# --------------------------------------------------------------------------- forecasters
def filter_config(loc_m: float) -> FilterConfig:
    return FilterConfig(k=40, prior_speed_logsd=0.30, prior_dir_sd_deg=25.0, prior_m_sd=0.02, prior_la_sd=0.30,
                        loc_m=loc_m, rw_wind_ms=0.4, rw_m=0.003, rw_la=0.03, infl=1.0)


def prior_ensemble(b: Burn, f: FilterConfig, rng) -> Ensemble:
    k = f.k
    sp, frm = b.wind_prior
    th = np.arctan2(-np.cos(np.radians(frm)), -np.sin(np.radians(frm)))      # blowing towards, math angle
    sp_k = sp * np.exp(rng.normal(0, f.prior_speed_logsd, k))
    th_k = th + np.radians(rng.normal(0, f.prior_dir_sd_deg, k))
    wind = np.stack([sp_k * np.cos(th_k), sp_k * np.sin(th_k)], axis=1)
    m = M_PRIOR + rng.normal(0, f.prior_m_sd, k)
    la = rng.normal(0, f.prior_la_sd, k)
    obs0 = b.burned(b.k0)
    psi0 = sdf(obs0)
    n = b.fc.n
    psi = np.empty((k, n, n))
    a_obs = obs0.sum()
    for i in range(k):
        g = gaussian_filter(rng.standard_normal((n, n)), INIT_CORR_M / CELL, mode="reflect")
        psi[i] = psi0 + INIT_SD_M * g / (g.std() + 1e-12)
        if ((psi[i] < 0) & obs0).sum() < 0.5 * a_obs:      # the perturbation must not erase the observed fire
            psi[i] = psi0
    ens = Ensemble(reinit(psi, CELL), wind, m, la)
    _bound(ens)
    return ens


def extrapolate(b: Burn, k: int, lead_s: float) -> np.ndarray:
    """EX: deterministic forecast (0/1) from pass k, normal speeds from the interval (k-1, k]. Cells newly
    lit at pass k count as already burned at k - 1, so a new ignition line does not read as fast spread."""
    now = b.burned(k)
    prev = b.burned(k - 1) | (b.lit_pass == k)
    dt = b.tod[k] - b.tod[k - 1]
    psi_now, psi_prev = sdf(now), sdf(prev)
    front = now & (np.abs(psi_now) <= CELL)
    if not front.any():
        return now.astype(float)
    speed = np.zeros_like(psi_now)
    speed[front] = np.maximum(psi_prev[front] - psi_now[front], 0.0) / dt
    _, (ir, ic) = distance_transform_edt(~front, return_indices=True)
    return ((psi_now - speed[ir, ic] * lead_s) < 0).astype(float)


# --------------------------------------------------------------------------- scores
def _front_xy(burned: np.ndarray, region: np.ndarray, b: Burn) -> np.ndarray:
    nb = np.zeros_like(burned)
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb |= np.roll(~burned, (dr, dc), axis=(0, 1))
    f = burned & nb & region & (b.edge >= EDGE_DROP_M)
    r, c = np.where(f)
    return np.c_[c * CELL, -r * CELL].astype(float)


def scored_cells(b: Burn, k: int, lead: int, excl: str) -> np.ndarray:
    """Cells of M unburned at pass k whose fate in (k, k + lead] the forecaster is responsible for."""
    U = b.mask & ~b.burned(k)
    if excl == "lineage":
        return U & ~(b.root > k)
    return U & ~((b.lit_pass > k) & (b.lit_pass <= k + lead))


def score(prob: np.ndarray, b: Burn, k: int, lead: int, excl: str) -> dict | None:
    S = scored_cells(b, k, lead, excl)
    new = b.burned(k + lead) & S
    a_new = float(new.sum())
    if a_new < MIN_NEW_CELLS:
        return None
    y = new.astype(float)
    out = {"new_ha": a_new * CELL ** 2 / 1e4,
           "sse_norm": float(((prob - y) ** 2)[S].sum() / a_new),
           "cover10": float((prob[new] >= 0.1).mean()),
           "area_ratio": float(prob[S].sum() / a_new)}
    p50 = (prob >= 0.5) & S
    out["iou50"] = float((p50 & new).sum() / max((p50 | new).sum(), 1))
    now = b.burned(k)
    region = b.mask & (S | now)
    fa = _front_xy(now | p50, region, b)
    ft = _front_xy(now | new, region, b)
    if len(fa) and len(ft):
        out["hausdorff_m"] = float(max(directed_hausdorff(fa, ft)[0], directed_hausdorff(ft, fa)[0]))
        mt = np.zeros(now.shape, bool)
        mt[np.round(-ft[:, 1] / CELL).astype(int), np.round(ft[:, 0] / CELL).astype(int)] = True
        ma = np.zeros(now.shape, bool)
        ma[np.round(-fa[:, 1] / CELL).astype(int), np.round(fa[:, 0] / CELL).astype(int)] = True
        d_t = distance_transform_edt(~mt) * CELL
        d_a = distance_transform_edt(~ma) * CELL
        out["mean_front_m"] = float(0.5 * (d_t[ma].mean() + d_a[mt].mean()))
    else:
        out["hausdorff_m"] = out["mean_front_m"] = float("nan")
    return out


# --------------------------------------------------------------------------- one burn
def _advance_with_ignitions(model, b: Burn, psi, inp, t_a: float, t_z: float):
    """Advance psi from t_a to t_z in sub-steps of <= SUBSTEP_S, inserting the ignitions lit in each."""
    n_sub = max(1, int(np.ceil((t_z - t_a) / SUBSTEP_S)))
    edges = np.linspace(t_a, t_z, n_sub + 1)
    for a, z in zip(edges[:-1], edges[1:]):
        psi = model.advance(psi, inp, (z - a) / 60.0)
        ip = ignition_psi(b, a, z)
        if ip is not None:
            psi = np.minimum(psi, ip[None])
    return psi


def _input_summary(ens) -> dict:
    sp = np.hypot(ens.wind[:, 0], ens.wind[:, 1])
    frm = (np.degrees(np.arctan2(-ens.wind[:, 0], -ens.wind[:, 1]))) % 360
    return {"wind_speed_mean": float(sp.mean()),
            "wind_from_mean": float(np.degrees(np.angle(np.exp(1j * np.radians(frm)).mean())) % 360),
            "m_mean": float(ens.m.mean()), "la_mean": float(ens.la.mean())}


def _observed_start(b: Burn, k: int, kk: int) -> np.ndarray:
    return np.broadcast_to(sdf(b.burned(k)), (kk, b.fc.n, b.fc.n)).copy()


def run_burn(name: str, loc_m: float = SECONDARY_LOC_M, excl: str = "lineage", thr: str = "18", methods=METHODS,
             verbose=True) -> list[dict]:
    b = load_burn(name, thr)
    f = filter_config(loc_m)
    d = DroneConfig()
    model = FrontModel(b.land)
    K = len(b.tod)
    issues = [k for k in range(b.k0 + 1, K - 1)]
    obs = {k: front_obs(b, k) for k in issues}
    recs = []
    bid = BURN_ID[name]
    base = {"burn": name, "loc_m": loc_m, "excl": excl, "thr": thr, "k0": b.k0}
    for meth in methods:
        tic = time.time()
        if meth in ("DI", "PI"):
            rng = np.random.default_rng((bid, 2))
            ens = prior_ensemble(b, f, rng)
            rng_f = np.random.default_rng((bid, 3, METHODS.index(meth)))
            for k in issues:
                if meth == "PI":
                    psi = _advance_with_ignitions(model, b, _observed_start(b, k - 1, f.k), ens.inputs(),
                                                  b.tod[k - 1], b.tod[k])
                    random_walk(ens, f, (b.tod[k] - b.tod[k - 1]) / 60.0, rng_f)
                    ens.psi = psi
                    if len(obs[k].pts) >= 3:
                        ens = analysis(ens, obs[k], b.land, d, f, update_inputs=True, rng=rng_f)
                inp = ens.inputs()
                summ = _input_summary(ens)
                psi_f, prev = _observed_start(b, k, f.k), b.tod[k]
                for L in LEADS:
                    if k + L >= K:
                        break
                    psi_f = model.advance(psi_f, inp, (b.tod[k + L] - prev) / 60.0)
                    prev = b.tod[k + L]
                    sc = score((psi_f < 0).mean(axis=0), b, k, L, excl)
                    if sc is not None:
                        recs.append({**base, "method": meth, "issue_k": k, "lead_passes": L,
                                     "lead_min": (b.tod[k + L] - b.tod[k]) / 60, "active": bool(b.active[k]),
                                     "n_obs": int(len(obs[k].pts)), **summ, **sc})
            if verbose:
                print(f"  {name} {meth}: {time.time() - tic:.0f} s", file=sys.stderr, flush=True)
            continue
        if meth in ("EX", "PE"):
            for k in issues:
                for L in LEADS:
                    if k + L >= K:
                        continue
                    lead_s = b.tod[k + L] - b.tod[k]
                    prob = extrapolate(b, k, lead_s) if meth == "EX" else b.burned(k).astype(float)
                    sc = score(prob, b, k, L, excl)
                    if sc is not None:
                        recs.append({**base, "method": meth, "issue_k": k, "lead_passes": L,
                                     "lead_min": lead_s / 60, "active": bool(b.active[k]), **sc})
            continue
        rng = np.random.default_rng((bid, 2))
        ens = prior_ensemble(b, f, rng)
        rng_f = np.random.default_rng((bid, 3, METHODS.index(meth)))
        t = b.tod[b.k0]
        for k in issues:
            # cycle to pass k in sub-steps, inserting the ignitions lit in each sub-step
            t_k = b.tod[k]
            ens.psi = _advance_with_ignitions(model, b, ens.psi, ens.inputs(), t, t_k)
            if meth == "JE":
                random_walk(ens, f, (t_k - t) / 60.0, rng_f)
            t = t_k
            if meth != "OL" and len(obs[k].pts) >= 3:
                ens = analysis(ens, obs[k], b.land, d, f, update_inputs=(meth == "JE"), rng=rng_f)
            inp = ens.inputs()
            summ = _input_summary(ens)
            psi_f, prev = ens.psi, b.tod[k]
            for L in LEADS:
                if k + L >= K:
                    break
                psi_f = model.advance(psi_f, inp, (b.tod[k + L] - prev) / 60.0)
                prev = b.tod[k + L]
                prob = (psi_f < 0).mean(axis=0)
                sc = score(prob, b, k, L, excl)
                if sc is not None:
                    recs.append({**base, "method": meth, "issue_k": k, "lead_passes": L,
                                 "lead_min": (b.tod[k + L] - b.tod[k]) / 60, "active": bool(b.active[k]),
                                 "n_obs": int(len(obs[k].pts)), **summ, **sc})
        if verbose:
            print(f"  {name} {meth} loc {loc_m:g}: {time.time() - tic:.0f} s", file=sys.stderr, flush=True)
    return recs


# --------------------------------------------------------------------------- statistics
def paired(recs, burn, a, b_, lead, key="sse_norm"):
    """Paired differences key(b_) - key(a) over issue passes (positive: a is better)."""
    A = {r["issue_k"]: r[key] for r in recs if r["burn"] == burn and r["method"] == a and r["lead_passes"] == lead}
    B = {r["issue_k"]: r[key] for r in recs if r["burn"] == burn and r["method"] == b_ and r["lead_passes"] == lead}
    common = sorted(set(A) & set(B))
    return np.array([B[t] - A[t] for t in common]), common


def _ang(a, b):
    return abs((a - b + 180) % 360 - 180)


COMPARISONS = (("DI", "PE", "E68"), ("PI", "DI", "E69"), ("PI", "EX", "E71"),
               ("PI", "PE", ""), ("DI", "EX", ""), ("SO", "OL", "sec"), ("JE", "SO", "sec"))


def e70(recs: list[dict], b: Burn) -> dict:
    """PI input check over the active issue passes (lead-1 records carry one input summary per pass):
    circular mean of the ensemble-mean wind direction within 45 deg of the tower during-fire mean, and the
    mean moisture more than 0.01 inside its bounds."""
    rr = [r for r in recs if r["method"] == "PI" and r["lead_passes"] == 1 and r.get("active")]
    if not rr:
        return {"n_active": 0, "pass": None}
    frm = np.degrees(np.angle(np.mean(np.exp(1j * np.radians([r["wind_from_mean"] for r in rr]))))) % 360
    m = float(np.mean([r["m_mean"] for r in rr]))
    lo, hi = asm.M_BOUNDS
    dev = _ang(frm, b.wind_during[1])
    out = {"n_active": len(rr), "wind_from": float(frm), "wind_speed": float(np.mean([r["wind_speed_mean"] for r in rr])),
           "dev_deg": float(dev), "m": m, "alpha": float(np.exp(np.mean([r["la_mean"] for r in rr]))),
           "alpha_at_bound": bool(np.mean([abs(r["la_mean"]) for r in rr]) > asm.LA_BOUNDS[1] - 0.05)}
    out["pass"] = bool(dev <= 45 and m - lo > 0.01 and hi - m > 0.01)
    return out


def report(recs: list[dict]) -> str:
    lines = []
    for burn in sorted({r["burn"] for r in recs}):
        rb = [r for r in recs if r["burn"] == burn]
        b = load_burn(burn, rb[0]["thr"])
        lines.append(f"## {burn} (excl {rb[0]['excl']}; secondary loc {SECONDARY_LOC_M:g} m)")
        lines.append(f"issue passes: {len({r['issue_k'] for r in rb})}, k0 = {b.k0}, active passes: "
                     f"{int(b.active[b.k0 + 1:len(b.tod) - 1].sum())} of {len(b.tod) - b.k0 - 2} issue passes")
        for L in LEADS:
            rl = [r for r in rb if r["lead_passes"] == L]
            if not rl:
                continue
            tag = " (PRIMARY)" if L == PRIMARY_LEAD else ""
            lines.append(f"### lead {L} pass(es){tag}, median {np.median([r['lead_min'] for r in rl]):.1f} min")
            lines.append("| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for m in METHODS:
                rr = [r for r in rl if r["method"] == m]
                if not rr:
                    continue
                med = lambda key: np.nanmedian([r[key] for r in rr])
                lines.append(f"| {m} | {len(rr)} | {med('sse_norm'):.3f} | {med('hausdorff_m'):.0f} | "
                             f"{med('mean_front_m'):.1f} | {med('iou50'):.2f} | {med('cover10'):.2f} | "
                             f"{med('area_ratio'):.2f} |")
            for a, b_, lab in COMPARISONS:
                x, common = paired(recs, burn, a, b_, L)
                if len(x) >= 3:
                    md, lo, hi = block_bootstrap_median(x)
                    verdict = ""
                    if lab.startswith("E") and L == PRIMARY_LEAD:
                        verdict = f"  -> {lab} {'holds' if lo > 0 else 'not supported'} on this burn"
                    lines.append(f"- {a} vs {b_}: median sse({b_}) - sse({a}) = {md:+.3f} [{lo:+.3f}, {hi:+.3f}], "
                                 f"{a} better in {int((x > 0).sum())}/{len(x)}{verdict}")
        pi = [r for r in rb if r["method"] == "PI" and r["lead_passes"] == PRIMARY_LEAD]
        if pi:
            cov = np.median([r["cover10"] for r in pi]); ar = np.median([r["area_ratio"] for r in pi])
            ok = cov >= 0.8 and 0.67 <= ar <= 1.5
            lines.append(f"E72 (PI calibration, primary lead): cover10 {cov:.2f}, area ratio {ar:.2f} -> "
                         f"{'holds' if ok else 'not supported'}")
        e = e70(rb, b)
        if e["n_active"]:
            lines.append(f"E70 (PI inputs over {e['n_active']} active passes): wind {e['wind_speed']:.2f} m/s from "
                         f"{e['wind_from']:.0f} deg (tower during fire {b.wind_during[0]:.2f} m/s from {b.wind_during[1]:.0f}; "
                         f"deviation {e['dev_deg']:.0f} deg), m {e['m']:.3f}, alpha {e['alpha']:.2f}"
                         f"{' (at bound)' if e['alpha_at_bound'] else ''} -> {'holds' if e['pass'] else 'not supported'}")
        else:
            lines.append("E70: no active pass with a PI record")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--burns", nargs="+", required=True)
    r.add_argument("--loc", type=float, default=SECONDARY_LOC_M)
    r.add_argument("--excl", choices=("lineage", "draft"), default="lineage")
    r.add_argument("--thr", default="18", choices=("15", "18", "22"))
    r.add_argument("--methods", nargs="+", default=list(METHODS))
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        with open(a.out, "a") as fh:
            for burn in a.burns:
                for rec in run_burn(burn, a.loc, a.excl, a.thr, tuple(a.methods)):
                    fh.write(json.dumps(rec) + "\n")
    else:
        import gzip
        recs = [json.loads(l) for f in a.files for l in (gzip.open(f, "rt") if f.endswith(".gz") else open(f))]
        print(report(recs))


if __name__ == "__main__":
    main()
