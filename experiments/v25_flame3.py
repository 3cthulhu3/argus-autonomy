"""v2.5: the frozen test on FLAME 3 nadir thermal plots.

Protocol: docs/design/v2.5-active-front.md, sections 4 to 8. Everything the protocol fixes is a constant or a
function here. What is left open until the screening is only how the raw files become a plot folder.

    python experiments/v25_flame3.py score --burn NAME --plots DIR [DIR ...] --out results/v25_NAME.json
    python experiments/v25_flame3.py verdict results/v25_A.json results/v25_B.json      (the two held-out burns)

A plot folder holds
  temp.npy   (T, H, W) registered frames, north up, native pixels: raw camera counts or deg C (`unit`)
  meta.json  t (s, one per frame), px_m, unit ("dn" or "c"), cell_m (1, or 2 by the registration rule), and
             lit_s: list of [start, end] (s) of documented ignition passes in view after the first fire (may be empty)
  valid.npy  (H, W) pixels inside the common footprint of all frames
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import binary_fill_holes, uniform_filter
from scipy.ndimage import distance_transform_edt as edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v25_active_front as af  # noqa: E402

BURNED_C, LO_C, HI_C = 80.0, 85.0, 155.0
DN_SCALE, DN_OFFSET = 0.0983, -268.86        # XT709 counts -> deg C, O'Neill et al. (2024), published code
INTERVALS_S = (15.0, 30.0, 60.0, 120.0)
TARGET_ADVANCE = 4.0                         # cells per interval (90th percentile), sets the interval
FRAME_TOL_S = 15.0                           # a grid time is observed if a frame lies at most this long before it
START_M2 = 200.0
LEADS, PRIMARY = (1, 3, 5), 3
MIN_ISSUE_PLOT, MIN_ISSUE_BURN, MIN_ADVANCE = 12, 20, 3.0
GUARD = 1.5                                  # cells: the ring next to the burned set
N_SHUFFLE, BLOCK, N_BOOT = 20, 5, 5000
NONINF, AREA = 0.02, (0.67, 1.5)
T0 = 273.15
VARIANTS = {"limits -20 C": dict(hi=HI_C - 20, lo=LO_C - 20), "limits +20 C": dict(hi=HI_C + 20, lo=LO_C + 20),
            "brightness averaged over 3 cells": dict(avg=3)}          # reported, not tested


def to_celsius(a, unit):
    return a * DN_SCALE + DN_OFFSET if unit == "dn" else np.asarray(a, float)


def _blocks(shape, px, cell):
    r, c = (np.floor((np.arange(n) + 0.5) * px / cell).astype(int) for n in shape)
    return r[:, None] * (c.max() + 1) + c[None, :], (r.max() + 1, c.max() + 1)


def reduce_plot(frames, t, px, valid, unit="c", cell=1.0):
    """Cell arrival time (s) and one image of cell temperature per frame.

    A pixel has burned once it exceeds BURNED_C in two consecutive frames (the later one dates it). A cell has
    burned once at least half of its pixels have: v2.4's rule. A cell mean would flag a cell that holds 1.3 % flame.
    """
    t = np.asarray(t, float)
    idx, (n, m) = _blocks(valid.shape, px, cell)
    size = np.bincount(idx.ravel(), minlength=n * m)
    whole = np.bincount(idx.ravel(), weights=valid.ravel(), minlength=n * m) >= size
    whole &= size >= 0.9 * np.median(size)                                   # cut cells at the border
    arrived, last, t_last = np.zeros(valid.shape, bool), np.zeros(valid.shape, bool), -np.inf
    arr, temp = np.full(n * m, np.inf), []
    for a, ti in zip(frames, t):
        c = to_celsius(a, unit)
        hot = c > BURNED_C
        if ti - t_last <= FRAME_TOL_S:
            arrived |= hot & last
        last, t_last = hot, ti
        half = np.bincount(idx.ravel(), weights=arrived.ravel(), minlength=n * m) >= size / 2
        arr[half & ~np.isfinite(arr)] = ti
        e = np.bincount(idx.ravel(), weights=((c + T0) ** 4).ravel(), minlength=n * m) / size
        temp.append((e ** 0.25 - T0).reshape(n, m).astype(np.float32))
    return arr.reshape(n, m), np.stack(temp), whole.reshape(n, m)


def on_grid(arr, temp, whole, t, dt, cell=1.0, lit_s=()):
    """The plot seen every dt seconds, in the form the estimator expects (or None if too little burns)."""
    t = np.asarray(t, float)
    tod = np.arange(t[0], t[-1] + 1e-6, dt)
    j = np.searchsorted(t, tod + 1e-6, side="right") - 1
    ok = tod - t[j] <= FRAME_TOL_S
    k_arr = np.where(np.isfinite(arr), np.ceil((arr - t[0]) / dt - 1e-9), np.inf)
    k_arr[~whole] = np.inf
    maps = [binary_fill_holes(k_arr <= k) & whole for k in range(len(tod))]
    start = [k for k in range(len(tod)) if maps[k].sum() * cell ** 2 >= START_M2]
    if not start:
        return None
    lit = np.array([[a, z] for a, z in lit_s], float).reshape(-1, 2)
    return SimpleNamespace(arr=k_arr, tod=tod, ok=ok, k0=start[0], mask=whole, seen=whole, burned=lambda k: maps[k],
                           root=af.lineage_by_touch(maps), temp=temp[j], cell=cell, dt=dt, lit=lit)


def _scored(b, k, lead, guard=0.0):
    burned = b.burned(k)
    s = b.mask & ~burned & ~(b.root > k)
    if guard:
        s &= edt(~burned) > guard
    return s, b.burned(k + lead) & s


def _advance(b, k, lead):
    """90th percentile distance (cells) from the burned set to the newly burned cells, or None."""
    _, y = _scored(b, k, lead)
    return float(np.percentile(edt(~b.burned(k))[y], 90)) if y.sum() >= af.MIN_NEW_CELLS else None


def choose_interval(plots):
    """One interval per burn, from arrival maps alone: 90th-percentile advance per interval closest to 4 cells,
    among the intervals that leave the burn adequate (all intervals if none does)."""
    med, enough = {}, {}
    for dt in INTERVALS_S:
        bs = [b for b in (on_grid(dt=dt, **p) for p in plots) if b is not None]
        a = [_advance(b, k, 1) for b in bs for k in range(b.k0, len(b.tod) - 1) if b.ok[k] and b.ok[k + 1]]
        a = [x for x in a if x is not None]
        med[dt] = float(np.median(a)) if a else np.nan
        enough[dt] = sum(n for good, n, _ in map(adequate, bs) if good) >= MIN_ISSUE_BURN
    c = [dt for dt in INTERVALS_S if np.isfinite(med[dt])]
    c = [dt for dt in c if enough[dt]] or c
    return min(c, key=lambda dt: abs(med[dt] - TARGET_ADVANCE)) if c else None, med


def issue_times(b, lead):
    """Grid times from which a forecast is scored: both ends observed, no documented ignition in between."""
    out = []
    for k in range(b.k0 + 1, len(b.tod) - lead):
        a, z = b.tod[k], b.tod[k + lead]
        if b.ok[k] and b.ok[k + lead] and not ((b.lit[:, 0] <= z) & (b.lit[:, 1] > a)).any():
            if _scored(b, k, lead)[1].sum() >= af.MIN_NEW_CELLS:
                out.append(k)
    return out


def adequate(b):
    """From the truth alone: enough issue times, and an advance that a 1-cell error cannot fake."""
    ks = issue_times(b, PRIMARY)
    adv = [_advance(b, k, PRIMARY) for k in ks]
    return len(ks) >= MIN_ISSUE_PLOT and np.median(adv) >= MIN_ADVANCE, len(ks), float(np.median(adv)) if adv else np.nan


def score_plot(b, hi=HI_C, lo=LO_C, avg=1, arms=("dist", "age", "abs", "age+abs", "abs_shuf")):
    """{(arm, lead, guard): {k: (sse_norm, forecast area / true area)}}"""
    temp = b.temp if avg == 1 else uniform_filter((b.temp + T0) ** 4, (0, avg, avg)) ** 0.25 - T0
    bin_ = b.cell / 3 / (b.dt / 60)
    ks = {lead: issue_times(b, lead) for lead in LEADS}
    wanted = sorted(set().union(*ks.values()))
    out = {}
    for arm in arms if wanted else ():
        seeds = range(N_SHUFFLE) if arm.endswith("_shuf") else (1,)
        acc = {}
        for seed in seeds:
            for k, lead, p in af.probability(b, temp, arm, wanted, LEADS, bin_, b.cell, hi, lo, seed):
                for guard in (0.0, GUARD):
                    s, y = _scored(b, k, lead, guard)
                    if k in ks[lead] and y.sum() >= af.MIN_NEW_CELLS:
                        q = (((p - y) ** 2)[s].sum() / y.sum(), p[s].sum() / y.sum())
                        acc.setdefault((arm, lead, guard), {}).setdefault(k, []).append(q)
        out.update({key: {k: tuple(np.mean(q, 0)) for k, q in d.items()} for key, d in acc.items()})
    return out


def interval(diffs, seed=0):
    """Median of the pooled differences with a 95 % interval: circular blocks of issue times within each plot."""
    rng = np.random.default_rng(seed)
    parts = []
    for d in (np.asarray(d, float) for d in diffs if len(d)):
        n = len(d)
        s = rng.integers(0, n, (N_BOOT, int(np.ceil(n / BLOCK))))
        parts.append(d[((s[:, :, None] + np.arange(BLOCK)) % n).reshape(N_BOOT, -1)[:, :n]])
    med = np.median(np.concatenate(parts, 1), 1)
    return (float(np.median(np.concatenate([np.asarray(d, float) for d in diffs]))),
            *(float(q) for q in np.quantile(med, [0.025, 0.975])))


def compare(scores, worse, better, lead=PRIMARY, guard=0.0):
    """sse(worse) - sse(better) per plot, and its summary; positive means that `better` is better."""
    d = []
    for s in scores:
        x, y = s.get((worse, lead, guard), {}), s.get((better, lead, guard), {})
        d.append([x[k][0] - y[k][0] for k in sorted(set(x) & set(y))])
    n = sum(map(len, d))
    if not n:
        return dict(n=0, median=np.nan, lo=np.nan, hi=np.nan, wins=0)
    m, lo, hi = interval(d)
    return dict(n=n, median=m, lo=lo, hi=hi, wins=int(sum((np.array(q) > 0).sum() for q in d)))


def burn_result(name, plots):
    """Interval, adequacy, scores and the five expectations for one burn."""
    dt, med = choose_interval(plots)
    res = dict(burn=name, interval_s=dt, advance_by_interval=med, plots=[], adequate=False)
    scores, varied = [], {name: [] for name in VARIANTS}
    for p in plots if dt else ():
        b = on_grid(dt=dt, **p)
        good, n, adv = adequate(b) if b is not None else (False, 0, np.nan)
        f = {} if b is None else {q: float(np.mean([(af.classes(b, b.temp, k, "abs", None, HI_C, LO_C)[af.front(b, k)]
                                                      == i).mean() for k in issue_times(b, PRIMARY)] or [np.nan]))
                                  for i, q in enumerate(("hot", "warm", "cold"))}
        res["plots"].append(dict(adequate=bool(good), issue_times=n, advance_cells=adv, front_share=f))
        if good:
            scores.append(score_plot(b))
            for name, kw in VARIANTS.items():
                varied[name].append({**scores[-1], **score_plot(b, arms=("abs",), **kw)})
            res["plots"][-1]["abs over dist"] = compare(scores[-1:], "dist", "abs")
            res["plots"][-1]["abs over age"] = compare(scores[-1:], "age", "abs")
    res["issue_times"] = sum(p["issue_times"] for p in res["plots"] if p["adequate"])
    res["adequate"] = res["issue_times"] >= MIN_ISSUE_BURN
    if not scores:
        return res
    c = {f"{b_} over {a}": compare(scores, a, b_) for a, b_ in
         (("dist", "abs"), ("dist", "age"), ("age", "abs"), ("dist", "abs_shuf"), ("age", "age+abs"))}
    res["comparisons"] = c
    res["outside_ring"] = {k: compare(scores, a, b_, guard=GUARD) for k, a, b_ in
                           (("abs over dist", "dist", "abs"), ("age over dist", "dist", "age"))}
    res["other_leads"] = {str(q): {"abs over dist": compare(scores, "dist", "abs", q),
                                   "abs over age": compare(scores, "age", "abs", q)} for q in LEADS if q != PRIMARY}
    res["variants"] = {name: compare(v, "dist", "abs") for name, v in varied.items()}
    area = [v[1] for s in scores for v in s.get(("abs", PRIMARY, 0.0), {}).values()]
    res["area_ratio"] = float(np.median(area))
    wins = lambda q: q["median"] > 0 and q["lo"] > 0  # noqa: E731
    res["holds"] = {"E73": wins(c["abs over dist"]), "E74": wins(c["age over dist"]),
                    "E75": c["abs over age"]["lo"] > -NONINF, "E75_superior": wins(c["abs over age"]),
                    "E76": not wins(c["abs_shuf over dist"]), "E77": AREA[0] <= res["area_ratio"] <= AREA[1],
                    "outside_ring": res["outside_ring"]["abs over dist"]["median"] > 0}
    return res


def verdict(burns):
    """An expectation holds only if it holds on both held-out burns, and only if both are adequate."""
    if len(burns) != 2 or not all(b["adequate"] for b in burns):
        return {"decided": False, "why": "two adequate held-out burns are needed"}
    h = {k: all(b["holds"][k] for b in burns) for k in burns[0]["holds"]}
    if not h["E76"]:
        text = "void: the shuffled control wins"
    elif h["E73"] and not h["outside_ring"]:
        text = "one image beats distance only next to the front: not separable from the shared camera, no external claim"
    elif h["E73"] and h["E75_superior"]:
        text = "one image beats distance and the fire's history"
    elif h["E73"] and h["E75"]:
        text = "one image beats distance and is not worse than the fire's history"
    elif h["E73"]:
        text = "one image beats distance; the history is needed"
    elif h["E74"]:
        text = "the front's state matters, but these temperatures do not show it"
    else:
        text = "the active front is not supported outside RxCADRE"
    return {"decided": True, "holds": h, "text": text}


def load_plot(folder):
    d = Path(folder)
    meta = json.loads((d / "meta.json").read_text())
    cell = float(meta.get("cell_m", 1))
    frames = np.load(d / "temp.npy", mmap_mode="r")
    if len(frames) != len(meta["t"]) or np.any(np.diff(meta["t"]) <= 0) or meta["unit"] not in ("dn", "c"):
        raise ValueError(f"{d}: one increasing time per frame and unit dn or c are needed")
    arr, temp, whole = reduce_plot(frames, meta["t"], meta["px_m"], np.load(d / "valid.npy"), meta["unit"], cell)
    return dict(arr=arr, temp=temp, whole=whole, t=np.array(meta["t"], float), cell=cell, lit_s=meta.get("lit_s", []))


def main(argv=None):
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("score")
    q.add_argument("--burn", required=True)
    q.add_argument("--plots", nargs="+", required=True)
    q.add_argument("--out", required=True)
    s.add_parser("verdict").add_argument("burns", nargs=2)
    a = p.parse_args(argv)
    if a.cmd == "score":
        res = burn_result(a.burn, [load_plot(d) for d in a.plots])
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: res.get(k) for k in ("burn", "interval_s", "adequate", "issue_times", "holds")}, indent=1))
    else:
        print(json.dumps(verdict([json.loads(Path(f).read_text()) for f in a.burns]), indent=1))


if __name__ == "__main__":
    main()
