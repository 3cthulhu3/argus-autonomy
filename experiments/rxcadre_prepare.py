"""v2.4-real, WP1: RxCADRE 2012 boom-lift LWIR -> rectified arrival-time grids.

Exploratory data preparation; not part of any pre-registered test. It turns the
per-pixel arrival maps of the D0 audit into per-burn ground grids that the
assimilation experiment reads.

Inputs (not distributed with this repository; all are public, US-Government funded,
"can be used without additional permissions or fees", citation requested):
  RDS-2017-0027  O'Brien, Loudermilk & Hornsby (2017): boom-lift LWIR, S3-S9
  RDS-2014-0031  Hudak & Bright (2014): burn-block polygons
  RDS-2016-0014  Hudak, Dickinson, Rodriguez & Bright (2016): surveyed points
plus the per-pixel arrival maps (``d0/*.npz``) and camera poses (``gis/pose_*.json``)
made during the audit.

For every 1 m ground cell of a box around the burn block, the cell centre (on a
plane fitted to the surveyed heights) is projected into the fixed camera; the
arrival time of the nearest pixel is read. Projecting cells into the image (rather
than pixels onto the ground) leaves no gaps at far range, where one pixel covers
several metres.

Per cell it also stores
  sigma_fp    the ground length of one pixel along the camera ray (m),
  sigma_pose  the s.d. of the cell's ground position under the pose covariance
              (Monte Carlo, 300 draws, seed 0),
so that sigma^2 = sigma_fp^2 + sigma_pose^2 + 1 m^2 is the observation error the
protocol prescribes.

Usage: python rxcadre_prepare.py <argus-data dir> <out dir>
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

F0 = 772.5        # px, from the 45 deg lens (IFOV 1.294 mrad; stated 1.3 mrad)
H = 25.9          # m, boom height
CELL = 1.0        # m
PAD = 30.0        # m around the polygon
MASK_PAD = 15.0   # m: evaluation mask = polygon expanded by this
SIG_MAX = 10.0    # m: cells whose total sigma exceeds this are outside the mask


def rot(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    fwd = np.array([np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), -np.sin(p)])
    right = np.array([np.cos(y), -np.sin(y), 0.0])
    down = np.cross(fwd, right)
    rr = right * np.cos(r) + down * np.sin(r)
    dd = -right * np.sin(r) + down * np.cos(r)
    return np.stack([rr, dd, fwd])


def project(P, C, yaw, pitch, roll, f=F0):
    v = (P - C) @ rot(yaw, pitch, roll).T
    return 320 + f * v[..., 0] / v[..., 2], 240 + f * v[..., 1] / v[..., 2], v[..., 2]


def backproject(u, v, C, yaw, pitch, roll, plane, f=F0):
    d = np.stack([(u - 320) / f, (v - 240) / f, np.ones_like(u)], -1) @ rot(yaw, pitch, roll)
    a, b, c0 = plane
    t = (a * C[0] + b * C[1] + c0 - C[2]) / (d[..., 2] - a * d[..., 0] - b * d[..., 1])
    return C[0] + t * d[..., 0], C[1] + t * d[..., 1]


def expand_poly(P, delta):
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


def inside(poly, x, y):
    from matplotlib.path import Path as MPath
    return MPath(poly).contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)


def low_range_arrival(zp: Path, burn: str, thr: float = 300.0):
    """Arrival > thr in the 0-500 C record (S9: the pre-ignition record that contains the
    first ~2 min of fire). Returns (arrival s from the record's first frame, epoch s of that frame)."""
    z = zipfile.ZipFile(zp)
    names = sorted([n for n in z.namelist() if f"{burn}_CSV/TempRange0-500/" in n and n.endswith(".csv")],
                   key=lambda n: int(re.search(r"_(\d+)\.csv$", n).group(1)))
    arr = np.full((480, 640), np.nan, np.float32)
    t0 = None
    for n in names:
        L = z.read(n).decode("latin-1").split("\n", 6)
        m = re.search(r"Time = (\d+):(\d+):(\d+):([\d.]+)", L[2])
        t = ((int(m.group(1)) * 24 + int(m.group(2))) * 60 + int(m.group(3))) * 60 + float(m.group(4))
        t0 = t if t0 is None else t0
        a = np.array(L[6].replace("\r", "").replace("\n", ",").strip(",").split(","), np.float32)[:480 * 640]
        a = a.reshape(480, 640)
        new = np.isnan(arr) & (a > thr) & (a <= 500.0)
        arr[new] = t - t0
    return arr, t0


def high_t0(zp: Path, burn: str, sub: str) -> float:
    z = zipfile.ZipFile(zp)
    names = [n for n in z.namelist() if f"{burn}_CSV/{sub}" in n and n.endswith(".csv")]
    first = min(names, key=lambda n: (re.search(r"Boom([A-C]?)_", n).group(1), int(re.search(r"_(\d+)\.csv$", n).group(1))))
    L = z.read(first).decode("latin-1").split("\n", 4)
    m = re.search(r"Time = (\d+):(\d+):(\d+):([\d.]+)", L[2])
    return ((int(m.group(1)) * 24 + int(m.group(2))) * 60 + int(m.group(3))) * 60 + float(m.group(4))


BURNS = {
    # burn: (arrival file, high-range sub-folder, pose file, pose key, wind prior (speed m/s, from deg) 6.2 m,
    #        10-min mean before the first frame, CSU-MAPS)
    "S5": ("S5_high.npz", "TempRange300-1500/", "pose_S5_ignition.json", None, (3.91, 339.0)),
    "S8": ("S8.npz", "", "pose_fire_based.json", "S8", (2.36, 312.0)),
    "S9": ("S9_high.npz", "TempRange300-1500/", "pose_S9_final.json", None, (3.44, 325.0)),
}


def main(base: Path, out: Path):
    import shapefile  # pyshp
    out.mkdir(parents=True, exist_ok=True)
    bp = json.loads((base / "gis/booms_plots.json").read_text())
    s = shapefile.Reader(str(base / "gis/Data/SurveyPointInformation"), encoding="latin-1")
    keys = [f[0] for f in s.fields][1:]
    recs = s.records()
    zp = base / "RDS-2017-0027.zip"
    rng = np.random.default_rng(0)
    for burn, (afile, sub, pfile, pkey, wind) in BURNS.items():
        pose = json.loads((base / "gis" / pfile).read_text())
        pose = pose[pkey] if pkey else pose
        C = np.array(pose["C"]); pl = pose["plane"]
        ang = np.array([pose["yaw"], pose["pitch"], pose["roll"]])
        cov = np.array(pose["cov"])[:3, :3]
        P = np.array(bp[burn]["plot"]); bx, by = bp[burn]["boom"]
        ign = np.array([(float(r[keys.index("Easting_X")]), float(r[keys.index("Northing_Y")]))
                        for r in recs if r[keys.index("Burn_Block")] == burn and r[keys.index("Instrument")] == "IgnitionLine"])
        # grid: square, north-up, row 0 at the top
        lo = P.min(0) - PAD; hi = P.max(0) + PAD
        n = int(np.ceil(max(hi - lo) / CELL))
        x0, ytop = lo[0], lo[1] + n * CELL
        cc, rr = np.meshgrid(np.arange(n), np.arange(n))
        X = x0 + (cc + 0.5) * CELL; Y = ytop - (rr + 0.5) * CELL
        Z = pl[0] * X + pl[1] * Y + pl[2]
        u, v, depth = project(np.stack([X, Y, Z], -1), C, *ang)
        vis = (depth > 0) & (u >= 0) & (u <= 639) & (v >= 0) & (v <= 479)
        ui = np.clip(np.round(u).astype(int), 0, 639); vi = np.clip(np.round(v).astype(int), 0, 479)
        d = np.load(base / "d0" / afile)
        grids = {}
        t_origin = high_t0(zp, burn, sub)
        offset = 0.0
        low = None
        if burn == "S9":       # fire starts in the 0-500 C record; time origin = its first frame
            low, t_low = low_range_arrival(zp, burn)
            offset = t_origin - t_low
            t_origin = t_low
        for thr in (300, 400, 500):
            a = d[f"arr{thr}"].astype(float) + offset
            if low is not None:
                la = low.astype(float) if thr == 300 else np.full_like(low, np.nan, dtype=float)
                a = np.where(np.isfinite(la), np.fmin(la, a), a)
            g = a[vi, ui]
            g = np.where(vis & ~np.isfinite(g), np.inf, g)   # visible, never burned in the record
            g[~vis] = np.nan                                   # not seen
            grids[thr] = g.astype(np.float32)
        # sigma_fp: ground length of one pixel along the ray (finite difference of one pixel row)
        x1, y1 = backproject(u, v + 0.5, C, *ang, pl)
        x2, y2 = backproject(u, v - 0.5, C, *ang, pl)
        sig_fp = np.hypot(x1 - x2, y1 - y2)
        # sigma_pose: Monte Carlo of the back-projected position of the cell's pixel
        S = rng.multivariate_normal(ang, cov, 300)
        acc = np.zeros((n, n)); acc2 = np.zeros((n, n)); accy = np.zeros((n, n)); accy2 = np.zeros((n, n))
        for sdraw in S:
            xx, yy = backproject(u, v, C, *sdraw, pl)
            acc += xx; acc2 += xx * xx; accy += yy; accy2 += yy * yy
        sig_pose = np.sqrt(np.maximum(acc2 / 300 - (acc / 300) ** 2, 0) + np.maximum(accy2 / 300 - (accy / 300) ** 2, 0))
        sigma = np.sqrt(sig_fp ** 2 + sig_pose ** 2 + 1.0)
        poly_in = inside(expand_poly(P, MASK_PAD), X, Y)
        mask = vis & poly_in & (sigma <= SIG_MAX)
        loc = lambda q: np.c_[q[:, 0] - x0, q[:, 1] - ytop]          # (east, north) in grid coords (north <= 0)
        np.savez_compressed(out / f"rxcadre_{burn}.npz",
                            arr300=grids[300], arr400=grids[400], arr500=grids[500],
                            mask=mask, sigma=sigma.astype(np.float32), sigma_fp=sig_fp.astype(np.float32),
                            sigma_pose=sig_pose.astype(np.float32),
                            n=n, cell_m=CELL, x0=x0, ytop=ytop,
                            polygon=loc(P), ignition=loc(ign), boom=loc(np.array([[bx, by]]))[0],
                            elev=Z.astype(np.float32), t_origin_doy_s=t_origin,
                            wind_prior=np.array(wind), pose=ang, pose_cov=cov)
        fin = grids[300][mask]
        print(f"{burn}: n={n} visible {vis.mean():.2f} mask cells {mask.sum()} "
              f"burned-in-mask {np.isfinite(fin).mean():.2f} arrival p5/50/95 "
              f"{np.round(np.percentile(fin[np.isfinite(fin)], [5, 50, 95]), 0)} "
              f"sigma in mask p50/p90 {np.percentile(sigma[mask], 50):.1f}/{np.percentile(sigma[mask], 90):.1f} m")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
