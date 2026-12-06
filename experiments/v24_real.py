"""v2.4-real: the v2.1 assimilation against measured fire fronts (RxCADRE 2012 S-units).

Design document: docs/design/v2.4-real.md. Data: data/rxcadre/rxcadre_<burn>.npz, made by
experiments/rxcadre_prepare.py from the public USDA Forest Service archives cited there.

Forecasters (paired prior draws):
  OL  prior inputs, initialised from the observed burned area at t0
  SO  EnKF update of the front from observed front points
  JE  EnKF update of the front and the inputs (wind, moisture, log ROS factor)
  EX  extrapolation (no physics): every front point keeps the normal speed it showed
      over the last analysis interval
  PE  persistence: the front does not move

No wind observation is assimilated (the boom carried no anemometer); tower wind is the
prior only. Observation error of a front point: sigma(x) from the prepared grid
(pixel footprint along the ray, camera-pose uncertainty, 1 m).

Usage:
  python experiments/v24_real.py run --burns S8 --loc 30 --dt 60 --out results/v24_screen_loc30.jsonl
  python experiments/v24_real.py report results/v24_heldout.jsonl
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
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter
from scipy.spatial.distance import directed_hausdorff

from argus_autonomy.assimilation import DroneConfig, Ensemble, FilterConfig, Obs, _bound, analysis, random_walk
from argus_autonomy.levelset import FrontConfig, FrontModel, Landscape, reinit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rxcadre"
BURN_ID = {"S5": 5, "S8": 8, "S9": 9}
FUEL_CODE = 101
BURNABLE_PAD_M = 0.0        # model fuel = the burn polygon (S8 pose fit: fire burns to the polygon edge, delta ~ 0)
EDGE_DROP_M = 3.0           # front points this close to the polygon edge are not observations
T0_AREA_M2 = 1000.0         # t0: first time the burned area in the mask reaches this (resolvable against sigma)
END_FRAC = 0.90             # t_end: burned area in the mask reaches this share of its final value
ISSUE_EVERY_S = 60.0
LEADS_S = (30.0, 60.0)
MIN_NEW_M2 = 25.0           # issue times with less true growth in the mask than this are excluded
MAX_POINTS = 30
INIT_SD_M, INIT_CORR_CELLS = 3.0, 20.0
METHODS = ("OL", "SO", "JE", "EX", "PE")


# --------------------------------------------------------------------------- data
@dataclass
class Burn:
    name: str
    arr: np.ndarray          # arrival (s); nan = not seen, inf = seen, never burned in the record
    mask: np.ndarray         # evaluation mask M
    sigma: np.ndarray        # observation error s.d. per cell (m)
    edge: np.ndarray         # distance of each cell to the polygon boundary (m)
    fc: FrontConfig
    land: Landscape
    wind_prior: tuple        # (speed m/s, from-direction deg), 6.2 m tower, 10 min before the record
    t0: float
    t_end: float

    def burned(self, t: float) -> np.ndarray:
        """Burned set at time t: cells whose arrival is <= t, with enclosed holes filled. A cell enclosed by
        the burned area is behind the front even if it never exceeded the temperature threshold."""
        with np.errstate(invalid="ignore"):
            return binary_fill_holes(self.arr <= t)


def _seg_dist(px, py, a, b):
    v = b - a
    t = np.clip(((px - a[0]) * v[0] + (py - a[1]) * v[1]) / (v @ v), 0, 1)
    return np.hypot(px - (a[0] + t * v[0]), py - (a[1] + t * v[1]))


def _expand(P, delta):
    cen = P.mean(0)
    out = []
    for k in range(4):
        a, b, c = P[k - 1], P[k], P[(k + 1) % 4]
        n1 = np.array([(b - a)[1], -(b - a)[0]]); n1 /= np.hypot(*n1)
        n2 = np.array([(c - b)[1], -(c - b)[0]]); n2 /= np.hypot(*n2)
        if (cen - b) @ n1 > 0:
            n1 = -n1
        if (cen - b) @ n2 > 0:
            n2 = -n2
        out.append(b + delta * (n1 + n2))
    return np.array(out)


def load_burn(name: str, thr: int = 300) -> Burn:
    d = np.load(DATA / f"rxcadre_{name}.npz")
    n = int(d["n"])
    arr = d[f"arr{thr}"].astype(float)
    mask = d["mask"].astype(bool)
    # model coordinates: cell (r, c) centre at east = c, north = -r (levelset.cell_xy, 1 m cells)
    P = d["polygon"] + np.array([-0.5, 0.5])
    rr, cc = np.indices((n, n), dtype=float)
    E, N = cc, -rr
    edge = np.min([_seg_dist(E, N, P[k], P[(k + 1) % 4]) for k in range(4)], axis=0)
    burnable = MPath(_expand(P, BURNABLE_PAD_M)).contains_points(np.c_[E.ravel(), N.ravel()]).reshape(n, n)
    fc = FrontConfig(n=n, cell_m=1.0, cfl=0.8, max_dt_min=0.05, reinit_every=20, ign_radius_m=0.0)
    land = Landscape(np.where(burnable, FUEL_CODE, 0), d["elev"].astype(float), fc)
    # time rules (fixed in the design)
    am = np.where(mask, arr, np.nan)
    fin = np.sort(am[np.isfinite(am)])
    t0 = float(fin[int(T0_AREA_M2) - 1])
    t_end = float(fin[int(np.ceil(END_FRAC * len(fin))) - 1])
    return Burn(name, arr, mask, d["sigma"].astype(float), edge, fc, land,
                tuple(float(v) for v in d["wind_prior"]), t0, t_end)


# --------------------------------------------------------------------------- observations
def sdf(burned: np.ndarray) -> np.ndarray:
    """Signed distance (m, 1 m cells), negative inside the burned set, zero level on cell faces."""
    if not burned.any():
        return np.full(burned.shape, 1e3)
    d_out = distance_transform_edt(~burned)
    d_in = distance_transform_edt(burned)
    return np.where(burned, -(d_in - 0.5), d_out - 0.5)


def front_obs(b: Burn, t: float) -> Obs:
    """Observed front points at time t: faces between a burned and an unburned cell, both in M,
    away from the polygon edge; at most MAX_POINTS, evenly spaced by angle about the burned centroid."""
    B = b.burned(t) & b.mask
    U = (~b.burned(t)) & b.mask
    pts, sig = [], []
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = np.roll(U, (-dr, -dc), axis=(0, 1))
        r, c = np.where(B & nb)
        ok = (r + dr >= 0) & (r + dr < b.fc.n) & (c + dc >= 0) & (c + dc < b.fc.n)
        r, c = r[ok], c[ok]
        keep = (b.edge[r, c] >= EDGE_DROP_M)
        r, c = r[keep], c[keep]
        pts.append(np.c_[c + 0.5 * dc, -(r + 0.5 * dr)])
        sig.append(b.sigma[r, c])
    pts = np.concatenate(pts); sig = np.concatenate(sig)
    if len(pts) == 0:
        return Obs(t, np.zeros((0, 2)), None, None, None, None, np.zeros(0))
    rb, cb = np.where(B)
    cx, cy = cb.mean(), -rb.mean()
    o = np.argsort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
    pts, sig = pts[o], sig[o]
    if len(pts) > MAX_POINTS:
        j = np.linspace(0, len(pts) - 1, MAX_POINTS).round().astype(int)
        pts, sig = pts[j], sig[j]
    return Obs(t, pts, None, None, None, None, sig)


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
    m = np.clip(0.10 + rng.normal(0, f.prior_m_sd, k), 0.02, 0.30)
    la = rng.normal(0, f.prior_la_sd, k)
    obs0 = b.burned(b.t0) & np.isfinite(b.arr)
    psi0 = sdf(obs0)
    n = b.fc.n
    psi = np.empty((k, n, n))
    a_obs = obs0.sum()
    for i in range(k):
        g = gaussian_filter(rng.standard_normal((n, n)), INIT_CORR_CELLS, mode="reflect")
        psi[i] = psi0 + INIT_SD_M * g / (g.std() + 1e-12)
        if ((psi[i] < 0) & obs0).sum() < 0.5 * a_obs:      # the perturbation must not erase the observed fire
            psi[i] = psi0
    ens = Ensemble(reinit(psi, 1.0), wind, m, la)
    _bound(ens)
    return ens


def extrapolate(b: Burn, t: float, dt_s: float, lead_s: float) -> np.ndarray:
    """EX: deterministic forecast (0/1). Normal speed at each current front cell = distance from the
    front at t - dt_s, extended to all cells from the nearest current front cell."""
    seen = np.isfinite(b.arr)
    now = b.burned(t) & seen
    prev = b.burned(t - dt_s) & seen
    psi_now, psi_prev = sdf(now), sdf(prev)
    front = now & (np.abs(psi_now) <= 1.0)
    if not front.any():
        return now.astype(float)
    speed = np.zeros_like(psi_now)
    speed[front] = np.maximum(psi_prev[front] - psi_now[front], 0.0) / dt_s          # m/s
    _, (ir, ic) = distance_transform_edt(~front, return_indices=True)
    s = speed[ir, ic]
    return ((psi_now - s * lead_s) < 0).astype(float)


# --------------------------------------------------------------------------- scores
def _front_cells(burned, b: Burn):
    edge_band = binary_dilation(~b.mask, iterations=1)
    nb = np.zeros_like(burned)
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb |= np.roll(~burned, (dr, dc), axis=(0, 1))
    f = burned & nb & b.mask & ~edge_band & (b.edge >= EDGE_DROP_M)
    r, c = np.where(f)
    return np.c_[c, -r].astype(float)


def score(prob: np.ndarray, b: Burn, t: float, lead_s: float) -> dict | None:
    U = b.mask & ~b.burned(t)
    new = b.burned(t + lead_s) & U
    a_new = float(new.sum())
    if a_new < MIN_NEW_M2:
        return None
    y = new.astype(float)
    out = {"new_m2": a_new,
           "sse_norm": float(((prob - y) ** 2)[U].sum() / a_new),
           "cover10": float((prob[new] >= 0.1).mean()),
           "area_ratio": float(prob[U].sum() / a_new)}
    p50 = (prob >= 0.5) & U
    out["iou50"] = float((p50 & new).sum() / max((p50 | new).sum(), 1))
    fa = _front_cells(b.burned(t) | (prob >= 0.5), b)
    ft = _front_cells(b.burned(t + lead_s), b)
    out["hausdorff_m"] = float(max(directed_hausdorff(fa, ft)[0], directed_hausdorff(ft, fa)[0])) \
        if len(fa) and len(ft) else float("nan")
    return out


# --------------------------------------------------------------------------- one burn
def run_burn(name: str, loc_m: float, dt_s: float, thr: int = 300, methods=METHODS, verbose=True) -> list[dict]:
    b = load_burn(name, thr)
    f = filter_config(loc_m)
    d = DroneConfig()
    model = FrontModel(b.land)
    issues = [t for t in np.arange(b.t0 + ISSUE_EVERY_S, b.t_end - max(LEADS_S) + 1e-6, ISSUE_EVERY_S)]
    if not issues:
        return []
    t_last = issues[-1]
    analyses = [t for t in np.arange(b.t0 + dt_s, t_last + 1e-6, dt_s)]
    obs = {round(t, 3): front_obs(b, t) for t in analyses}
    checkpoints = sorted({round(t, 3) for t in analyses} | {round(t, 3) for t in issues})
    recs = []
    bid = BURN_ID[name]
    for meth in methods:
        tic = time.time()
        if meth in ("EX", "PE"):
            for ti in issues:
                for lead in LEADS_S:
                    prob = extrapolate(b, ti, dt_s, lead) if meth == "EX" else \
                        (b.burned(ti) & np.isfinite(b.arr)).astype(float)
                    sc = score(prob, b, ti, lead)
                    if sc is not None:
                        recs.append({"burn": name, "method": meth, "issue_s": float(ti), "lead_s": lead,
                                     "t0": b.t0, "loc_m": loc_m, "dt_s": dt_s, "thr": thr, **sc})
            continue
        rng = np.random.default_rng((bid, 2))
        ens = prior_ensemble(b, f, rng)
        rng_f = np.random.default_rng((bid, 3, METHODS.index(meth)))
        t = b.t0
        for tc in checkpoints:
            ens.psi = model.advance(ens.psi, ens.inputs(), (tc - t) / 60.0)
            if meth == "JE":
                random_walk(ens, f, (tc - t) / 60.0, rng_f)
            t = tc
            if meth != "OL" and tc in obs and len(obs[tc].pts) >= 3:
                ens = analysis(ens, obs[tc], b.land, d, f, update_inputs=(meth == "JE"), rng=rng_f)
            if any(abs(tc - ti) < 1e-3 for ti in issues):
                inp = ens.inputs()
                psi_f, prev = ens.psi, 0.0
                sp = np.hypot(ens.wind[:, 0], ens.wind[:, 1])
                frm = (np.degrees(np.arctan2(-ens.wind[:, 0], -ens.wind[:, 1]))) % 360
                for lead in sorted(LEADS_S):
                    psi_f = model.advance(psi_f, inp, (lead - prev) / 60.0)
                    prev = lead
                    prob = (psi_f < 0).mean(axis=0)
                    sc = score(prob, b, tc, lead)
                    if sc is not None:
                        recs.append({"burn": name, "method": meth, "issue_s": float(tc), "lead_s": lead,
                                     "t0": b.t0, "loc_m": loc_m, "dt_s": dt_s, "thr": thr,
                                     "wind_speed_mean": float(sp.mean()),
                                     "wind_from_mean": float(np.degrees(np.angle(np.exp(1j * np.radians(frm)).mean())) % 360),
                                     "m_mean": float(ens.m.mean()), "la_mean": float(ens.la.mean()),
                                     "n_obs": int(len(obs[tc].pts)) if tc in obs else 0, **sc})
        if verbose:
            print(f"  {name} {meth}: {time.time() - tic:.0f} s", file=sys.stderr, flush=True)
    return recs


# --------------------------------------------------------------------------- statistics
def block_bootstrap_median(x: np.ndarray, block: int = 3, n_boot: int = 5000, seed: int = 0):
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = np.arange(max(n - block + 1, 1))
    meds = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.choice(starts, nb)
        idx = np.concatenate([np.arange(k, min(k + block, n)) for k in s])[:n]
        meds[i] = np.median(x[idx])
    return float(np.median(x)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def paired(recs: list[dict], burn: str, a: str, b_: str, lead: float, key: str = "sse_norm"):
    """Paired differences key(b_) - key(a) over issue times (positive: a is better)."""
    A = {r["issue_s"]: r[key] for r in recs if r["burn"] == burn and r["method"] == a and r["lead_s"] == lead}
    B = {r["issue_s"]: r[key] for r in recs if r["burn"] == burn and r["method"] == b_ and r["lead_s"] == lead}
    common = sorted(set(A) & set(B))
    return np.array([B[t] - A[t] for t in common]), common


def report(recs: list[dict]) -> str:
    lines = []
    burns = sorted({r["burn"] for r in recs})
    for burn in burns:
        lines.append(f"## {burn}")
        rb = [r for r in recs if r["burn"] == burn]
        lines.append(f"issue times: {len({r['issue_s'] for r in rb})}, t0 = {rb[0]['t0']:.0f} s")
        for lead in LEADS_S:
            lines.append(f"### lead +{int(lead)} s: median over issue times")
            lines.append("| method | sse_norm | hausdorff_m | iou50 | cover10 | area_ratio |")
            lines.append("|---|---|---|---|---|---|")
            for m in METHODS:
                rr = [r for r in rb if r["method"] == m and r["lead_s"] == lead]
                if not rr:
                    continue
                med = lambda k: np.nanmedian([r[k] for r in rr])
                lines.append(f"| {m} | {med('sse_norm'):.3f} | {med('hausdorff_m'):.1f} | {med('iou50'):.2f} | "
                             f"{med('cover10'):.2f} | {med('area_ratio'):.2f} |")
            for a, b_ in (("JE", "OL"), ("JE", "SO"), ("JE", "EX"), ("SO", "OL"), ("JE", "PE")):
                x, common = paired(recs, burn, a, b_, lead)
                if len(x) >= 3:
                    med, lo, hi = block_bootstrap_median(x)
                    wins = int((x > 0).sum())
                    lines.append(f"- {a} vs {b_}: median sse({b_}) - sse({a}) = {med:+.3f} [{lo:+.3f}, {hi:+.3f}], "
                                 f"{a} better in {wins}/{len(x)}")
        je = [r for r in rb if r["method"] == "JE" and r["lead_s"] == LEADS_S[-1]]
        if je:
            last = max(je, key=lambda r: r["issue_s"])
            lines.append(f"JE inputs at the last issue time: wind {last['wind_speed_mean']:.2f} m/s from "
                         f"{last['wind_from_mean']:.0f} deg, m {last['m_mean']:.3f}, alpha {np.exp(last['la_mean']):.2f}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--burns", nargs="+", required=True)
    r.add_argument("--loc", type=float, required=True)
    r.add_argument("--dt", type=float, default=60.0)
    r.add_argument("--thr", type=int, default=300)
    r.add_argument("--methods", nargs="+", default=list(METHODS))
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        with open(a.out, "a") as fh:
            for burn in a.burns:
                for rec in run_burn(burn, a.loc, a.dt, a.thr, tuple(a.methods)):
                    fh.write(json.dumps(rec) + "\n")
    else:
        recs = [json.loads(l) for f in a.files for l in open(f)]
        print(report(recs))


if __name__ == "__main__":
    main()
