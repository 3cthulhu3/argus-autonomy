"""v2.5: attacks on the protocol, run on burns already seen and on synthetic plots. Nothing here is a test of it.

    python experiments/v25_audit.py --wasp <dir> --out results/v25_audit.md

  ring        do abs and age still beat dist when the cells next to the burned set are not scored?
  thresholds  does the gain of abs depend on the two thresholds?
  shuffle     how often does a random permutation of the classes pass the rule of E73?
  bootstrap   false positives and power of the interval at the protocol's sample sizes
  camera      synthetic drone plots with known fire: what does a truth read from the predictor's camera add?
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.ndimage import distance_transform_edt as edt
from scipy.ndimage import shift as subpixel
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v25_active_front as af  # noqa: E402
import v25_flame3 as f3  # noqa: E402

LEAD = 3
BURNS = ("L2G", "L1G", "L2F", "2011_608A", "2011_703C")


def sse(b, img, arm, guard=0.0, truth=None, **kw):
    """{k: sse_norm} at the primary lead; `truth` (maps per pass) replaces the camera's own later maps."""
    out = {}
    for k, lead, p in af.probability(b, img, arm, range(b.k0 + 1, len(b.tod) - 1), (LEAD,), **kw):
        s = b.mask & ~b.burned(k) & ~(b.root > k)
        if guard:
            s &= edt(~b.burned(k)) > guard
        y = (b.burned(k + lead) if truth is None else truth[k + lead]) & s
        if y.sum() >= af.MIN_NEW_CELLS:
            out[k] = float(((p - y) ** 2)[s].sum() / y.sum())
    return out


def gain(worse, better):
    d = np.array([worse[k] - better[k] for k in sorted(set(worse) & set(better))])
    return (np.nan, np.nan, np.nan, 0, 0) if not len(d) else (*f3.interval([d]), int((d > 0).sum()), len(d))


def cell(g):
    return "n/a" if not g[4] else f"{g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}], {g[3]}/{g[4]}"


def wasp(folder):
    folder, burns = Path(folder), {}
    for n in BURNS:
        b, r = af.load_2011(folder, n) if n in af.SITES_2011 else af.load_2012(folder, n)
        maps = [b.burned(k) for k in range(len(b.tod))]
        b = type("Seen", (), {**{q: getattr(b, q) for q in ("name", "arr", "tod", "k0", "mask", "root")},
                              "burned": staticmethod(lambda k, maps=maps: maps[k])})
        burns[n] = (b, r)
    return burns


# ----------------------------------------------------------------- synthetic plots
PX, SIZE, FRAME = 0.25, 64, 5.0
F = int(1 / PX)


def world(kind, seed, rate=0.7, minutes=70):
    """Line fire in 8 m strips. `stops`: half of the strips stop, half of those keep smouldering at 250 C.
    `uniform`: every strip advances alike and half of them smoulder, so brightness says nothing about spread."""
    g = np.random.default_rng(seed)
    n = SIZE * F
    y = (np.arange(n) + 0.5) * PX
    strip = (y // 8).astype(int)
    m = strip.max() + 1
    rough = gaussian_filter(g.normal(size=(n, n)), 6)
    arr = np.maximum((y[:, None] - 6 + 0.6 * rough / rough.std()) / rate, 0)
    stop, hot = np.full(m, np.inf), np.zeros(m, bool)
    q = g.permutation(m)[:m // 2]
    if kind == "stops":
        stop[q] = g.uniform(5, 25, len(q))
        q = q[:len(q) // 2]
    hot[q] = True
    arr = np.where(arr > stop[strip][None, :], np.inf, arr) * 60
    return arr, np.broadcast_to(hot[strip][None, :], arr.shape), minutes * 60.0, g


def film(arr, hot, end, g, jitter):
    """Frames in deg C: 25 s of flame, then cooling; blur of one pixel; correlated registration error (m)."""
    j = np.zeros(2)
    for t in np.arange(0, end, FRAME):
        a = t - arr
        temp = np.full(arr.shape, 25.0)
        m = a >= 0
        temp[m] = np.where(a[m] < 25, 600.0, np.where(hot[m], 250.0, 25 + 275 * np.exp(-(a[m] - 25) / 90)))
        j = 0.9 * j + np.sqrt(1 - 0.81) * g.normal(size=2) * jitter
        e = gaussian_filter((temp + f3.T0) ** 4, 1.0)
        yield subpixel(e, j / PX, order=1, mode="nearest") ** 0.25 - f3.T0


def camera(kind, seed, jitter, dt=120.0):
    """Gain of abs over dist for two truth rules, scored by the camera's own maps and by the true fire."""
    arr, hot, end, g = world(kind, seed)
    t = np.arange(0, end, FRAME)
    major, temp, whole = f3.reduce_plot(film(arr, hot, end, g, jitter), t, PX, np.ones(arr.shape, bool))
    first = np.argmax(temp > f3.BURNED_C, 0)
    mean = np.where((temp > f3.BURNED_C).any(0), t[first], np.inf)            # the draft's rule: cell mean above 80 C
    real = np.sort(arr.reshape(SIZE, F, SIZE, F).transpose(0, 2, 1, 3).reshape(SIZE, SIZE, -1), -1)[..., F * F // 2 - 1]
    out = {}
    for rule, a in (("cell mean", mean), ("half of the pixels", major)):
        b = f3.on_grid(a, temp, whole, t, dt)
        truth = [binary_fill_holes(real <= x) for x in b.tod]
        kw = dict(bin_=1 / 3 / (dt / 60), cell=1.0, hi=f3.HI_C, lo=f3.LO_C)
        out[rule] = [gain(sse(b, b.temp, "dist", truth=q, **kw), sse(b, b.temp, "abs", truth=q, **kw)) for q in (None, truth)]
    return out


# ----------------------------------------------------------------- statistics
def series(x, n, rho, g, shift):
    """Autocorrelated series with the spread of the observed differences x, symmetric about `shift`."""
    z = np.empty(n)
    z[0] = g.normal()
    for i in range(1, n):
        z[i] = rho * z[i - 1] + np.sqrt(1 - rho ** 2) * g.normal()
    c = x - np.median(x)
    return np.quantile(np.concatenate([c, -c]), norm.cdf(z)) + shift


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--wasp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--worlds", type=int, default=8)
    a = p.parse_args(argv)
    L = ["# v2.5 audit: attacks on the protocol", "",
         "Made by `experiments/v25_audit.py`. Seen burns and synthetic plots only; no FLAME 3 file was opened.",
         "Gains are median paired differences in sse_norm at a lead of 3 passes, with 95 % block-bootstrap intervals "
         "and issue times won. Positive means that the first-named arm is better.", ""]
    burns = wasp(a.wasp)
    base = {n: {q: sse(b, r, q) for q in ("dist", "age", "abs")} for n, (b, r) in burns.items()}

    L += ["## The ring next to the front", "", "| Burn | Cells not scored | abs over dist | age over dist | abs over age |",
          "|---|---|---|---|---|"]
    for n, (b, r) in burns.items():
        for guard in (0.0, 1.5, 2.5):
            s = base[n] if not guard else {q: sse(b, r, q, guard) for q in ("dist", "age", "abs")}
            L.append(f"| {n} | {'none' if not guard else f'within {guard} cells'} | {cell(gain(s['dist'], s['abs']))} | "
                     f"{cell(gain(s['dist'], s['age']))} | {cell(gain(s['age'], s['abs']))} |")
        print(n, "ring done", flush=True)

    L += ["", "## Thresholds", "", "Median gain of abs over dist (over age) for other class limits, in multiples of the background.",
          "", "| HI, LO | " + " | ".join(BURNS) + " |", "|---|" + "---|" * len(BURNS)]
    for hi, lo in ((2.5, 1.5), (3, 1.5), (3, 2), (4, 1.5), (4, 2), (4, 2.5), (5, 2), (6, 1.5), (6, 2.5)):
        row = []
        for n, (b, r) in burns.items():
            s = base[n]["abs"] if (hi, lo) == (4, 2) else sse(b, r, "abs", hi=hi, lo=lo)
            row.append(f"{gain(base[n]['dist'], s)[0]:+.3f} ({gain(base[n]['age'], s)[0]:+.3f})")
        L.append(f"| {hi}, {lo} | " + " | ".join(row) + " |")
        print("thresholds", hi, lo, flush=True)

    L += ["", "## Shuffled control", "", "| Burn | Permutations that pass the rule of E73 | Largest median gain |", "|---|---|---|"]
    for n in ("L2G", "L1G", "L2F"):
        g = [gain(base[n]["dist"], sse(*burns[n], "abs_shuf", seed=s)) for s in range(f3.N_SHUFFLE)]
        L.append(f"| {n} | {sum(x[0] > 0 and x[1] > 0 for x in g)} of {len(g)} | {max(x[0] for x in g):+.3f} |")

    D = {n: {c: np.array([s[x][k] - s[y][k] for k in sorted(set(s[x]) & set(s[y]))])
             for c, x, y in (("abs over dist", "dist", "abs"), ("age over dist", "dist", "age"), ("abs over age", "age", "abs"))}
         for n, s in base.items()}
    g, f3.N_BOOT, keep = np.random.default_rng(11), 800, f3.N_BOOT
    rate = lambda x, n, shift, thr=0.0: np.mean([f3.interval([series(x, n, 0.65, g, shift)])[1] > thr for _ in range(a.reps)])  # noqa: E731
    L += ["", "## Bootstrap: false positives", "",
          "Series with no true gain, the spread seen on the five burns and a lag-1 correlation of 0.65 (the seen rank "
          "correlations of abs over dist are 0.64 to 0.81). The nominal rate is 2.5 %.", "",
          "| Issue times | One burn passes | Both of two burns pass |", "|---|---|---|"]
    for n in (12, 20, 30, 40):
        q = np.mean([rate(D[b]["abs over dist"], n, 0.0) for b in BURNS])
        L.append(f"| {n} | {100 * q:.0f} % | {100 * q * q:.1f} % |")
    L += ["", "## Power on one burn, if its gain equals that of a seen burn (30 issue times)", "",
          "| Gain as on | abs over dist (E73) | age over dist (E74) | abs not worse than age (E75) | abs better than age |", "|---|---|---|---|---|"]
    for n in BURNS:
        d = D[n]
        q = [rate(d[c], 30, np.median(d[c]), t) for c, t in (("abs over dist", 0), ("age over dist", 0), ("abs over age", -f3.NONINF), ("abs over age", 0))]
        L.append(f"| {n} | " + " | ".join(f"{100 * x:.0f} %" for x in q) + " |")
    print("bootstrap done", flush=True)

    f3.N_BOOT = 1000
    L += ["", "## One camera for truth and predictor", "",
          f"Synthetic plots, {a.worlds} per row: 64 m, 70 min, 0.7 m/min, interval 120 s. `stops`: half of the front stops and part of it "
          "smoulders. `uniform`: the front advances alike everywhere, so brightness carries nothing.", "",
          "| World | Registration error (m) | Truth rule | Gain of abs, camera's truth | Gain of abs, true fire | Plots that pass E73's rule |",
          "|---|---|---|---|---|---|"]
    for kind in ("uniform", "stops"):
        for jitter in (0.0, 0.3, 0.6):
            res = [camera(kind, 100 + s, jitter) for s in range(a.worlds)]
            for rule in res[0]:
                own, true = ([r[rule][i] for r in res] for i in (0, 1))
                L.append(f"| {kind} | {jitter} | {rule} | {np.nanmedian([x[0] for x in own]):+.3f} | {np.nanmedian([x[0] for x in true]):+.3f} | "
                         f"{sum(x[0] > 0 and x[1] > 0 for x in own)} of {len(own)} |")
            print("camera", kind, jitter, flush=True)
    f3.N_BOOT = keep
    Path(a.out).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
