"""v2.4-wasp, WP1: RxCADRE 2012 WASP mosaics -> 6 m pass-arrival grids with ignitions and wind.

Exploratory data preparation; not part of any pre-registered test. Produces, per burn, the
grid that experiments/v24_wasp.py reads (design: docs/design/v2.4-real.md, section 6 onwards).

Inputs (public, US-Government funded, "can be used without additional permissions or fees";
citations in data/wasp/README.md):
  RDS-2016-0008  WASP LWIR mosaics per overpass (W/m^2, UTM 16N)
  RDS-2016-0007  per-site frame times (*_allimages_w_time.csv)
  RDS-2017-0065  ignition tracks (ATV GPS points with UTC times; file geodatabase)
  RDS-2014-0031  burn-block polygons
  RDS-2016-0014  surveyed points (ground heights)
  RDS-2015-0027  CSU-MAPS tower wind

Rules (fixed before any forecaster is run):
  burned at pass k     union over passes <= k of pixels > THR x site background median exitance,
                       after a one-step binary opening (THR = 1.8; 1.5 and 2.2 kept for sensitivity)
  6 m aggregation      a cell is seen if >= half its sub-pixels were ever seen; its arrival pass is the
                       median of its seen sub-pixels' arrival passes (never burned = infinity)
  pass time            mean GPS time of the mosaic's frames, minus 16 s (GPS - UTC in 2012)
  ignition times       ATV GPS times; L2F run 3 from the six time-stamped notes, interpolated along the
                       track by arc length; L1G run 4 (no times): each track point gets the time of the
                       first pass that shows burning within 6 m of it
  wind prior           6.2 m vector mean over the 10 min before t0 (L2G, L2F: 2 s 2-D sonic; L1G: 7.2 m
                       10 Hz sonic, toward-vector (-Ux, -Uy), speed / 1.2). The orientation and the
                       speed ratio come from the three deployments with both instruments (S789, L2G, L2F:
                       offset -0.8 / +3.8 / +0.8 deg, 7.2 m / 6.2 m speed ratio 1.14-1.26)
  t0                   first pass at which >= 2 ha of the evaluation mask has burned (holes filled)

Usage: python wasp_prepare.py <argus-data dir> <out dir>
"""

from __future__ import annotations

import glob
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
CELL = 6.0
PAD = 60.0
MASK_PAD = 15.0
T0_HA = 2.0
LEAP_S = 16.0
THRS = (1.5, 1.8, 2.2)
SITES = {
    # site: (polygon name, csv stem, fuel code, met source)
    "2012_L1G": ("L1G", "L1G", 101, "L1G_sonic"),
    "2012_L2G": ("L2G", "L2G", 101, "L2G"),
    "2012_L2F": ("L2F", "L2F", 2, "L2F"),
}
IGN_LAYERS = {
    "2012_L1G": ("ATV_B70CL1G_ignition", (1, 2, 3, 5), "ATV_B70CL1G_ignition4_line"),
    "2012_L2G": ("ATV_B70EL2G_ignition", (1, 2, 3, 4), None),
    "2012_L2F": ("ATV_B70EL2F_ignition", (1, 2), None),
}


def mosaic_times(base: Path, site: str, stem: str):
    import pandas as pd
    d = pd.read_csv(base / "wasp/times" / f"{stem}_allimages_w_time.csv")
    d.columns = [c.strip() for c in d.columns]
    sat = dict(zip(d["frame #"].astype(int), d["SAT TIME"].astype(float)))
    ms = sorted(glob.glob(str(base / "wasp/Data" / site / "*_mosaic_*.tif")),
                key=lambda m: int(re.search(r"mosaic_(\d+)_", m).group(1)))
    out = []
    for m in ms:
        a, b = map(int, re.search(r"mosaic_(\d+)_(\d+)\.tif$", m).groups())
        ts = [sat[f] for f in range(a, b + 1) if f in sat]
        out.append((m, float(np.mean(ts)) % 86400 - LEAP_S))
    return out


def native_arrival(ms):
    """Pass index of first burning per native pixel, for each threshold factor; and the seen mask."""
    import tifffile
    from scipy.ndimage import binary_opening
    metas = []
    for m, _ in ms:
        with tifffile.TiffFile(m) as t:
            p = t.pages[0]
            tp = p.tags["ModelTiepointTag"].value; sc = p.tags["ModelPixelScaleTag"].value
            metas.append((tp[3], tp[4], sc[0], p.shape))
    dx = metas[0][2]
    x0 = min(m[0] for m in metas); y1 = max(m[1] for m in metas)
    W = int(np.ceil((max(m[0] + m[3][1] * dx for m in metas) - x0) / dx))
    H = int(np.ceil((y1 - min(m[1] - m[3][0] * dx for m in metas)) / dx))
    grids = []
    for (m, _), (tx, ty, _, sh) in zip(ms, metas):
        a = tifffile.imread(m).astype(np.float32); a[a == 65535] = np.nan
        g = np.full((H, W), np.nan, np.float32)
        c0 = int(round((tx - x0) / dx)); r0 = int(round((y1 - ty) / dx))
        g[r0:r0 + sh[0], c0:c0 + sh[1]] = a
        grids.append(g)
    bg = float(np.median([np.nanmedian(g) for g in grids]))
    seen = np.zeros((H, W), bool)
    arr = {f: np.full((H, W), np.inf, np.float32) for f in THRS}
    for k, g in enumerate(grids):
        seen |= np.isfinite(g)
        v = np.nan_to_num(g, nan=0.0)
        for f in THRS:
            b = binary_opening(v > f * bg, iterations=1)
            arr[f][b & ~np.isfinite(arr[f])] = k
    return arr, seen, x0, y1, dx, bg


def block_reduce(arr_n, seen_n, x0n, y1n, dxn, P):
    f = int(round(CELL / dxn))
    lo = P.min(0) - PAD; hi = P.max(0) + PAD
    c_lo = int(np.floor((lo[0] - x0n) / CELL)) * f; c_hi = int(np.ceil((hi[0] - x0n) / CELL)) * f
    r_lo = int(np.floor((y1n - hi[1]) / CELL)) * f; r_hi = int(np.ceil((y1n - lo[1]) / CELL)) * f
    H, W = arr_n.shape
    pad = lambda a, val: np.pad(a, ((max(0, -r_lo), max(0, r_hi - H)), (max(0, -c_lo), max(0, c_hi - W))),
                                constant_values=val)
    A = pad(arr_n, np.inf); S = pad(seen_n, False)
    ro, co = max(0, -r_lo), max(0, -c_lo)
    A = A[r_lo + ro:r_hi + ro, c_lo + co:c_hi + co]; S = S[r_lo + ro:r_hi + ro, c_lo + co:c_hi + co]
    nr, nc = A.shape[0] // f, A.shape[1] // f
    Ab = A[:nr * f, :nc * f].reshape(nr, f, nc, f).transpose(0, 2, 1, 3).reshape(nr, nc, f * f)
    Sb = S[:nr * f, :nc * f].reshape(nr, f, nc, f).transpose(0, 2, 1, 3).reshape(nr, nc, f * f)
    seen = Sb.mean(-1) >= 0.5
    Am = np.where(Sb, Ab, np.nan)
    with np.errstate(all="ignore"):
        arr = np.nanmedian(np.where(np.isinf(Am), 1e9, Am), axis=-1)
    arr = np.where(arr >= 1e8, np.inf, arr)
    arr[~seen] = np.nan
    x0 = x0n + c_lo * dxn; ytop = y1n - r_lo * dxn
    return arr.astype(np.float32), seen, x0, ytop


def read_ignitions(base: Path, site: str, tod, arr_n, x0n, y1n, dxn):
    import shapely
    from pyogrio.raw import read
    p = str(base / "ign/Data/RxCADRE_2011_2012_ignition_data.gdb")
    prefix, runs, untimed = IGN_LAYERS[site]

    def tsec(s):
        m = re.search(r"(\d{1,2})[.:](\d{2})[.:](\d{2}(?:\.\d+)?)", str(s))
        if m:
            return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        s = str(s).strip().split(".")[0]
        if s.isdigit() and len(s) >= 5:
            s = s.zfill(6); return int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:6])
        return np.nan

    pts = []
    for k in runs:
        meta, _, _, fields = read(p, layer=f"{prefix}{k}", read_geometry=False)
        F = {n: np.asarray(v) for n, v in zip(meta["fields"], fields)}
        t = np.array([tsec(v) for v in F["UTCTIME"]])
        ok = np.isfinite(t)
        pts.append(np.c_[F["EASTING"].astype(float)[ok], F["NORTHING"].astype(float)[ok], t[ok], np.full(ok.sum(), k)])
    if site == "2012_L2F":                      # run 3: six time-stamped notes, interpolated along the track
        meta, _, geom, fields = read(p, layer="ATV_B70EL2F_ignition3")
        F = {n: np.asarray(v) for n, v in zip(meta["fields"], fields)}
        notes = np.array([[*shapely.from_wkb(g).coords[0][:2], tsec(t)] for g, t in zip(geom, F["TIME"])])
        _, _, lg, _ = read(p, layer="ATV_B70EL2F_ignition3_line")
        line = shapely.line_merge(shapely.from_wkb(lg[0]))
        if line.geom_type != "LineString":
            line = max(line.geoms, key=lambda g: g.length)
        s_notes = np.array([line.project(shapely.Point(x, y)) for x, y, _ in notes])
        o = np.argsort(s_notes); s_notes, t_notes = s_notes[o], notes[o, 2]
        s = np.arange(0, line.length, 1.0)
        xy = np.array([line.interpolate(v).coords[0][:2] for v in s])
        t = np.interp(s, s_notes, t_notes)
        if t_notes[0] > t_notes[-1]:            # monotone in the direction of travel
            t = np.interp(s, s_notes[::-1], t_notes[::-1]) if np.all(np.diff(t_notes[::-1]) >= 0) else t
        pts.append(np.c_[xy, t, np.full(len(t), 3)])
    if untimed:                                 # L1G run 4: time of first burning within 6 m, from WASP
        _, _, lg, _ = read(p, layer=untimed)
        line = shapely.from_wkb(lg[0])
        segs = line.geoms if hasattr(line, "geoms") else [line]
        xy = np.concatenate([np.array([sg.interpolate(v).coords[0][:2] for v in np.arange(0, sg.length, 3.0)])
                             for sg in segs])
        r = np.round((y1n - xy[:, 1]) / dxn).astype(int); c = np.round((xy[:, 0] - x0n) / dxn).astype(int)
        rad = int(np.ceil(6.0 / dxn)); t = np.full(len(xy), np.nan)
        for i, (ri, ci) in enumerate(zip(r, c)):
            w = arr_n[max(0, ri - rad):ri + rad + 1, max(0, ci - rad):ci + rad + 1]
            if w.size and np.isfinite(w).any():
                t[i] = tod[int(np.nanmin(np.where(np.isfinite(w), w, np.nan)))]
        ok = np.isfinite(t)
        pts.append(np.c_[xy[ok], t[ok], np.full(ok.sum(), 4)])
    return np.concatenate(pts)


def wind_series(base: Path, src: str):
    """Return (t_utc_seconds_of_day, toward_east, toward_north) at 6.2 m."""
    import pandas as pd
    if src == "L1G_sonic":
        d = pd.read_csv(base / "met/Data/L1G/CSU-MAPS_10Hz_L1G.dat", skiprows=[0, 2, 3], usecols=[0, 7, 8],
                        na_values=["NAN"], encoding="latin-1", on_bad_lines="skip")
        d.columns = ["t", "ux", "uy"]
        d["ux"] = pd.to_numeric(d["ux"], errors="coerce"); d["uy"] = pd.to_numeric(d["uy"], errors="coerce")
        t = pd.to_datetime(d["t"], format="mixed", errors="coerce")
        d = d[t.notna()]; t = t[t.notna()].reset_index(drop=True); d = d.reset_index(drop=True)
        u, v = -d["ux"].to_numpy() / 1.2, -d["uy"].to_numpy() / 1.2
    else:
        d = pd.read_csv(base / f"met/Data/L2G_L2F/CSU-MAPS_{src}_T_RH_WS_WD.dat", skiprows=[0, 2, 3], low_memory=False)
        t = pd.to_datetime(d["TIMESTAMP(UTC)"], format="mixed")
        s = d["wspd6.2m"].astype(float).to_numpy(); r = np.radians(d["wdir6.2m"].astype(float).to_numpy())
        u, v = -s * np.sin(r), -s * np.cos(r)
    return t, u, v


def vec_mean(t, u, v, day, a, b):
    sod = (t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second + t.dt.microsecond / 1e6).to_numpy()
    m = (t.dt.date.astype(str).to_numpy() == day) & (sod >= a) & (sod < b) & np.isfinite(u) & np.isfinite(v)
    U, V = np.nanmean(u[m]), np.nanmean(v[m])
    return float(np.hypot(U, V)), float(np.degrees(np.arctan2(-U, -V)) % 360), int(m.sum())


DAYS = {"2012_L1G": "2012-11-04", "2012_L2G": "2012-11-10", "2012_L2F": "2012-11-11"}


def main(base: Path, out: Path):
    import shapefile
    from matplotlib.path import Path as MPath
    from scipy.ndimage import binary_fill_holes
    out.mkdir(parents=True, exist_ok=True)
    polys = {sr.record[0]: np.array(sr.shape.points)
             for sr in shapefile.Reader(str(base / "gis/Data/2012_fire_perimeters/2012_burn_block_perimeters")).shapeRecords()}
    s = shapefile.Reader(str(base / "gis/Data/SurveyPointInformation"), encoding="latin-1")
    keys = [f[0] for f in s.fields][1:]; recs = s.records()
    for site, (pname, stem, fuel, met) in SITES.items():
        ms = mosaic_times(base, site, stem)
        tod = np.array([t for _, t in ms])
        arr_n, seen_n, x0n, y1n, dxn, bg = native_arrival(ms)
        P = polys[pname]
        out_arr = {}
        for f in THRS:
            a6, seen6, x0, ytop = block_reduce(arr_n[f], seen_n, x0n, y1n, dxn, P)
            out_arr[f] = a6
        n_r, n_c = seen6.shape
        n = max(n_r, n_c)                         # square grid for the level set (FrontConfig n x n)
        sq = lambda a, v: np.pad(a, ((0, n - n_r), (0, n - n_c)), constant_values=v)
        seen6 = sq(seen6, False); out_arr = {f: sq(a, np.nan) for f, a in out_arr.items()}
        rr, cc = np.indices((n, n)); X = x0 + (cc + 0.5) * CELL; Y = ytop - (rr + 0.5) * CELL
        cen = P[:-1].mean(0) if np.allclose(P[0], P[-1]) else P.mean(0)

        def inside(poly, pad=0.0):
            path = MPath(poly)
            pts = np.c_[X.ravel(), Y.ravel()]
            if pad == 0:
                return path.contains_points(pts).reshape(n, n)
            return path.contains_points(pts, radius=-2 * pad).reshape(n, n) | path.contains_points(pts).reshape(n, n)

        poly_in = inside(P)
        from scipy.ndimage import distance_transform_edt
        mask = seen6 & (distance_transform_edt(~poly_in) * CELL <= MASK_PAD)
        # ground plane from surveyed points of the block
        Z = np.array([[float(r[keys.index("Easting_X")]), float(r[keys.index("Northing_Y")]), float(r[keys.index("Ellipsoid_")])]
                      for r in recs if r[keys.index("Burn_Block")] == pname])
        coef = np.linalg.lstsq(np.c_[Z[:, 0], Z[:, 1], np.ones(len(Z))], Z[:, 2], rcond=None)[0]
        elev = coef[0] * X + coef[1] * Y + coef[2]
        ign = read_ignitions(base, site, tod, arr_n[1.8], x0n, y1n, dxn)
        # t0: first pass with >= T0_HA burned in the mask (holes filled)
        a18 = out_arr[1.8]
        k0 = next(k for k in range(len(tod)) if (binary_fill_holes(a18 <= k) & mask).sum() * CELL ** 2 >= T0_HA * 1e4)
        t_ser, u, v = wind_series(base, met)
        prior = vec_mean(t_ser, u, v, DAYS[site], tod[k0] - 600, tod[k0])
        during = vec_mean(t_ser, u, v, DAYS[site], tod[k0], tod[-1])
        loc = lambda q: np.c_[q[:, 0] - x0, q[:, 1] - ytop]
        np.savez_compressed(out / f"wasp_{pname}.npz",
                            arr15=out_arr[1.5], arr18=out_arr[1.8], arr22=out_arr[2.2], seen=seen6, mask=mask,
                            n=n, cell_m=CELL, x0=x0, ytop=ytop, tod=tod, k0=k0, polygon=loc(P), elev=elev.astype(np.float32),
                            ign_xy=loc(ign[:, :2]), ign_t=ign[:, 2], ign_run=ign[:, 3], fuel=fuel, bg=bg,
                            wind_prior=np.array(prior[:2]), wind_during=np.array(during[:2]),
                            native_dx=dxn)
        fin = a18[mask]
        print(f"{pname}: n={n} ({n_r}x{n_c}) mask {mask.sum()} cells ({mask.sum() * 36 / 1e4:.0f} ha), "
              f"burned in mask {np.isfinite(fin).mean():.2f}, passes {len(tod)}, k0={k0} ({tod[k0] / 3600:.3f} h UTC), "
              f"ignition pts {len(ign)} (runs {sorted(set(ign[:, 3].astype(int)))}, "
              f"{np.nanmin(ign[:, 2]) / 3600:.3f}-{np.nanmax(ign[:, 2]) / 3600:.3f} h), "
              f"wind prior {prior[0]:.2f} m/s from {prior[1]:.0f} deg (n={prior[2]}), during {during[0]:.2f} from {during[1]:.0f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
