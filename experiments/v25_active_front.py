"""v2.5: is the active part of the front visible in one thermal image? (exploration on RxCADRE WASP)

Design and protocol: docs/design/v2.5-active-front.md. The estimator below (`classes`, `probability`) is the
method the protocol freezes; this script also reproduces the exploratory scores that motivated it. The rules
for the FLAME 3 plots (temperatures, truth, interval, statistics, verdict) are in experiments/v25_flame3.py.

    python experiments/v25_active_front.py explore --wasp <dir with Data/ and times/> --out results/v25_explore.csv

<dir> holds the public mosaics (RDS-2016-0008) and frame times (RDS-2016-0007), as in data/wasp/README.md.

Definitions
  front cell   burned cell within 1.5 cells of unburned ground
  ratio        thermal exitance / site background median; per cell the maximum over 3 x 3 cells
  forecast     P(cell burns within the lead) = g_c(distance to the burned set / lead time), c = class of the
               nearest burned cell. g_c is a non-increasing histogram learned from the same fire's past
               intervals only, shrunk to the curve pooled over classes.
Arms (classes of the nearest burned cell)
  dist         one class (no information about the front)
  age          passes since that cell burned: <= 1, 2-3, > 3            (needs the fire's history)
  abs          ratio >= 4, 2-4, < 2                                     (needs the current image only)
  age+abs      both
  rel          ratio terciles of the recent front (the rule that failed on 2011; kept for the record)
  *_shuf       the same classes, permuted over the front cells (control)
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, binary_opening, label, maximum_filter
from scipy.ndimage import distance_transform_edt as edt

sys.path.insert(0, str(Path(__file__).resolve().parent))

CELL = 6.0                       # m
N_BINS, BIN = 39, 0.5            # distance / time bins, m/min
DECAY = 0.8                      # weight of a past interval per pass of age
SHRINK = 20.0                    # cells of pooled curve added to each class
MIN_NEW_CELLS = 10
HI, LO = 4.0, 2.0                # ratio classes of `abs`
N_CLASSES = {"dist": 1, "age": 3, "abs": 3, "age+abs": 9, "rel": 3, "abs_shuf": 3, "rel_shuf": 3}
LEADS = (1, 3, 5, 8)
SITES_2011 = {"2011_608A": "608a", "2011_703C": "703c"}


# --------------------------------------------------------------------------- estimator (frozen by the protocol)
def front(b, k):
    burned = b.burned(k)
    return burned & (edt(burned) <= 1.5)


def _ratio(ratio_k):
    return maximum_filter(np.nan_to_num(ratio_k, nan=0.0), 3)


def classes(b, ratio, k, arm, rng, hi=HI, lo=LO):
    """Class of every burned cell at pass k, from images up to k only."""
    burned = b.burned(k)
    age = k - np.where(burned & np.isfinite(b.arr), b.arr, -9)
    c_age = np.where(age <= 1, 0, np.where(age <= 3, 1, 2))
    r = _ratio(ratio[k])
    c_abs = np.where(r >= hi, 0, np.where(r >= lo, 1, 2))
    if arm == "dist":
        return np.zeros_like(c_age)
    if arm == "age":
        return c_age
    if arm == "age+abs":
        return 3 * c_age + c_abs
    if arm.startswith("rel"):
        pool = np.concatenate([_ratio(ratio[j])[front(b, j)] for j in range(max(b.k0, k - 3), k + 1)])
        t = np.quantile(pool, [1 / 3, 2 / 3])
        c = np.where(r >= t[1], 0, np.where(r >= t[0], 1, 2))
    else:
        c = c_abs.copy()
    if arm.endswith("_shuf"):
        f = front(b, k)
        c[f] = rng.permutation(c[f])
    return c


def _curves(h, k):
    """Non-increasing P(burned | v, class) from the past intervals h[i] = [class][burned, exposed][bin]."""
    H = sum(DECAY ** (k - i) * h[i] for i in h)
    n, d = H[:, 0].sum(0), H[:, 1].sum(0)
    pooled = n / np.maximum(d, 1e-9)
    out = []
    for q in range(H.shape[0]):
        c = (H[q, 0] + SHRINK * pooled) / (H[q, 1] + SHRINK)
        c[d <= 0] = np.nan
        ok = np.isfinite(c)
        if ok.any():
            c[:np.argmax(ok)] = c[np.argmax(ok)]
        out.append(np.minimum.accumulate(np.where(ok | (np.arange(N_BINS) < np.argmax(ok)), c, 1.0)))
    return np.array(out)


def probability(b, ratio, arm, k_issue, lead_passes, bin_=BIN, cell=CELL, hi=HI, lo=LO, seed=1):
    """Yield (k, L, P) for every issue pass k in ``k_issue`` and lead L in ``lead_passes``.

    ``b.ok`` (optional) marks the passes that were observed; an interval with an unobserved end teaches nothing.
    """
    rng = np.random.default_rng(seed)
    ok = getattr(b, "ok", np.ones(len(b.tod), bool))
    nc, edges, h, cache = N_CLASSES[arm], np.arange(N_BINS + 1) * bin_, {}, {}

    def geom(k):
        if k not in cache:
            d, (ir, ic) = edt(~b.burned(k), return_indices=True)
            cache[k] = (d * cell, classes(b, ratio, k, arm, rng, hi, lo)[ir, ic])
        return cache[k]

    K = len(b.tod)
    for k in range(b.k0 + 1, max(k_issue) + 1):
        if ok[k - 1] and ok[k]:
            prev = b.burned(k - 1)
            d, c = geom(k - 1)
            v = d / ((b.tod[k] - b.tod[k - 1]) / 60)
            exposed = b.mask & ~prev & (b.root != k)      # newly lit at k is known at k; later ignitions are not
            new = b.burned(k) & exposed
            h[k] = np.array([[np.histogram(v[m & (c == q)], edges)[0] for m in (new, exposed)] for q in range(nc)], float)
        if not h or not ok[k]:
            continue
        g = _curves(h, k)
        d, c = geom(k)
        cache.pop(k - 1, None)
        if k in k_issue:
            for lead in lead_passes:
                if k + lead < K:
                    v = d / ((b.tod[k + lead] - b.tod[k]) / 60)
                    i = np.minimum((v / bin_).astype(int), N_BINS - 1)
                    yield k, lead, np.where(v < N_BINS * bin_, g[c, i], 0.0)


def score(p, b, k, lead):
    """v2.4's sse_norm with the lineage exclusion; 1 = 'the front does not move'."""
    s = b.mask & ~b.burned(k) & ~(b.root > k)
    y = b.burned(k + lead) & s
    n = y.sum()
    return None if n < MIN_NEW_CELLS else float(((p - y) ** 2)[s].sum() / n)


def run(b, ratio, arm, leads=LEADS):
    issue = range(b.k0 + 1, len(b.tod) - 1)
    out = []
    for k, lead, p in probability(b, ratio, arm, issue, leads):
        s = score(p, b, k, lead)
        if s is not None:
            out.append((b.name, arm, k, lead, s))
    return out


# --------------------------------------------------------------------------- WASP input
def _mosaics(wasp, site):
    return sorted(glob.glob(str(wasp / "Data" / site / "*_mosaic_*.tif")),
                  key=lambda m: int(re.search(r"mosaic_(\d+)_", m).group(1)))


def _read(path):
    import tifffile
    with tifffile.TiffFile(path) as t:
        p = t.pages[0]
        tie, sc = p.tags["ModelTiepointTag"].value, p.tags["ModelPixelScaleTag"].value
        a = p.asarray().astype(np.float32)
    a[a == 65535] = np.nan
    return a, tie[3], tie[4], sc[0]


def _index(shape_mask, tx, ty, dx, x0, ytop):
    r, c = np.where(shape_mask)
    return r, c, np.floor((ytop - (ty - (r + 0.5) * dx)) / CELL).astype(int), np.floor((tx + (c + 0.5) * dx - x0) / CELL).astype(int)


def _cell_max(im, x0, ytop, n, m):
    a, tx, ty, dx = im
    r, c, ri, ci = _index(np.isfinite(a), tx, ty, dx, x0, ytop)
    ok = (ci >= 0) & (ci < m) & (ri >= 0) & (ri < n)
    out = np.full((n, m), -1.0, np.float32)
    np.maximum.at(out, (ri[ok], ci[ok]), a[r[ok], c[ok]])
    out[out < 0] = np.nan
    return out


def load_2012(wasp, name):
    import v24_wasp as w
    b = w.load_burn(name)
    d = np.load(w.DATA / f"wasp_{name}.npz")
    ims = _mosaics(wasp, f"2012_{name}")
    assert len(ims) == len(b.tod)
    ratio = np.stack([_cell_max(_read(m), float(d["x0"]), float(d["ytop"]), int(d["n"]), int(d["n"])) for m in ims])
    return b, ratio / float(d["bg"])


def lineage_by_touch(burned):
    """Root pass per cell where ignitions are not timed: new fire that touches no burned cell was lit at that pass;
    all other new fire inherits the root of the nearest burned cell."""
    root, prev, eight = np.full(burned[0].shape, -1), np.zeros(burned[0].shape, bool), np.ones((3, 3))
    for k, cur in enumerate(burned):
        new = cur & ~prev
        if new.any():
            comp, _ = label(new, eight)
            touch = np.unique(comp[new & binary_dilation(prev, eight)]) if prev.any() else []
            lit = new & ~np.isin(comp, touch)
            root[lit] = k
            spread = new & ~lit
            if spread.any():
                _, (ir, ic) = edt(~prev, return_indices=True)
                root[spread] = root[ir[spread], ic[spread]]
        prev = cur
    return root


def load_2011(wasp, site):
    """2011 burns: no burn-block polygon and no timed ignitions (rules fixed before any score, design doc section 4)."""
    import pandas as pd
    ims = _mosaics(wasp, site)
    t = pd.read_csv(wasp / "times" / f"{SITES_2011[site]}_allimages_w_time.csv")
    t.columns = [c.strip() for c in t.columns]
    sat = dict(zip(pd.to_numeric(t["frame #"], errors="coerce"), pd.to_numeric(t["SAT TIME"], errors="coerce")))
    tod = []
    for m in ims:
        a, z = map(int, re.search(r"mosaic_(\d+)_(\d+)\.tif$", m).groups())
        tod.append(np.nanmean([sat.get(f, np.nan) for f in range(a, z + 1)]))
    im = [_read(m) for m in ims]
    bg = float(np.median([np.nanmedian(i[0]) for i in im]))
    dx = im[0][3]
    x0 = np.floor(min(i[1] for i in im) / CELL) * CELL - 60
    ytop = np.ceil(max(i[2] for i in im) / CELL) * CELL + 60
    m = int((max(i[1] + i[0].shape[1] * dx for i in im) + 60 - x0) // CELL) + 1
    n = int((ytop - min(i[2] - i[0].shape[0] * dx for i in im) + 60) // CELL) + 1
    f = max(1, int(round(CELL / dx)))
    arr, seen, ratio = np.full((n, m), np.inf), np.zeros((n, m), bool), []
    for k, (a, tx, ty, _) in enumerate(im):
        ratio.append(_cell_max(im[k], x0, ytop, n, m) / bg)
        hot = binary_opening(np.nan_to_num(a) > 1.8 * bg)
        r, c, ri, ci = _index(np.isfinite(a), tx, ty, dx, x0, ytop)
        num, den = np.zeros((n, m)), np.zeros((n, m))
        np.add.at(num, (ri, ci), hot[r, c])
        np.add.at(den, (ri, ci), 1)
        seen |= den >= f * f / 2
        arr[(den > 0) & (num >= den / 2) & (num > 0) & ~np.isfinite(arr)] = k

    def burned(k):
        return binary_fill_holes(arr <= k) & seen

    K = len(ims)
    closed = binary_closing(np.pad(burned(K - 1), 10), iterations=5)
    mask = binary_dilation(binary_fill_holes(closed)[10:-10, 10:-10], iterations=2) & seen
    lab, _ = label(mask)
    mask = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])          # deviation D1: largest component only
    root = lineage_by_touch([burned(k) for k in range(K)])
    ha = np.array([(burned(k) & mask).sum() * CELL ** 2 / 1e4 for k in range(K)])
    b = SimpleNamespace(name=site, arr=np.where(seen, arr, np.nan), tod=np.array(tod), k0=int(np.argmax(ha >= 2)),
                        mask=mask, seen=seen, root=root, burned=burned)
    return b, np.stack(ratio)


def cmd_explore(args):
    import csv
    wasp, rows = Path(args.wasp), []
    for name in args.burns:
        b, ratio = load_2011(wasp, name) if name in SITES_2011 else load_2012(wasp, name)
        for arm in N_CLASSES:
            rows += run(b, ratio, arm)
        med = {a: np.median([r[4] for r in rows if r[0] == b.name and r[1] == a and r[3] == 3]) for a in N_CLASSES}
        print(b.name, " ".join(f"{a} {v:.3f}" for a, v in med.items()), flush=True)
    with open(args.out, "w", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["burn", "arm", "issue_pass", "lead_passes", "sse_norm"])
        wr.writerows([(*r[:4], f"{r[4]:.6f}") for r in rows])


def main(argv=None):
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    e = s.add_parser("explore")
    e.add_argument("--wasp", required=True)
    e.add_argument("--burns", nargs="+", default=["L2G", "L1G", "L2F", *SITES_2011])
    e.add_argument("--out", required=True)
    args = p.parse_args(argv)
    {"explore": cmd_explore}[args.cmd](args)


if __name__ == "__main__":
    main()
