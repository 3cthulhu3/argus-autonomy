"""v2.3: letting the filter choose where the drone looks (docs/design/v2.3-targeted-observation.md).

    python experiments/v23.py scan --range 23000 23100            # eligibility of seeds, truth only
    python experiments/v23.py screen --cand 8                     # four arms, the 26 eligible screening seeds
    python experiments/v23.py screen --cand 12
    python experiments/v23.py screen-report                       # choice of C (design doc §7)
    python experiments/v23.py heldout                             # after the protocol commit only
    python experiments/v23.py e60                                 # calibration subset, arm T with the E60 branch
    python experiments/v23.py report                              # verdicts on E56-E61

Every scenario is appended to a .jsonl.gz file as it finishes, so an interrupted run resumes
where it stopped. Scenarios are deterministic per seed.
"""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

from argus_autonomy.assimilation import ExperimentConfig, make_world
from argus_autonomy.targeting import ARMS, MATTER_COVER, eligibility, run_scenario_planned

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

# ------------------------------------------------------------------ fixed before any held-out run
FILTER = {"rw_wind_ms": 0.8}             # v2.1 FROZEN, unchanged
SCREEN_RANGE, N_SCREEN = (23000, 23100), 26     # all eligible seeds in the range (design doc §5)
HELDOUT_RANGE, N_HELDOUT = (23100, 24000), 150
N_E60 = 50
ISSUES, LEADS = (20, 30, 40), (15, 30)
FROZEN_CAND: int | None = 12             # chosen by the screening rule of §7 (results/v23_screen.md)


def _cfg() -> ExperimentConfig:
    return ExperimentConfig().with_filter(**FILTER)


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load(path: Path) -> list[dict]:
    """Rows of a .jsonl.gz file. A run that was killed mid-write leaves a truncated gzip member and
    possibly a partial last line; the complete rows before it are kept."""
    if not path.exists():
        return []
    rows = []
    try:
        with gzip.open(path, "rt") as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    break
    except (EOFError, OSError):
        pass
    return rows


def _compact(path: Path) -> list[dict]:
    """Rewrite ``path`` with its complete rows. A killed run leaves a truncated gzip member;
    appending after it would make every later row unreadable."""
    rows = load(path)
    if path.exists():
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fh:
            for r in rows:
                fh.write(json.dumps(r, default=_json) + "\n")
        tmp.replace(path)
    return rows


def _append(path: Path, fn, jobs, workers: int = 2):
    done = {r["seed"] for r in _compact(path)}
    todo = [j for j in jobs if j[0] not in done]
    print(f"{path.name}: {len(done)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(workers) as ex, gzip.open(path, "at") as fh:
        for i, row in enumerate(ex.map(fn, todo)):
            fh.write(json.dumps(row, default=_json) + "\n")
            fh.flush()
            if i % 5 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)


# ------------------------------------------------------------------ jobs
def _elig_job(args):
    seed, = args
    cfg = _cfg()
    times = np.arange(cfg.drone.t_alert_min + cfg.drone.obs_every_min, cfg.drone.t_last_obs_min + 1e-9,
                      cfg.drone.obs_every_min)
    w = make_world(cfg.world, seed, float(times[-1]))
    el = eligibility(w, times, cfg.drone)
    return {"seed": seed, "shift": w.shift_t is not None, "wind_ms": float(np.hypot(*w.wind_mean)), **el}


def _arm_job(args):
    seed, n_cand, arms, e60 = args
    return run_scenario_planned(_cfg(), seed, arms=arms, n_cand=n_cand, e60=e60)


def eligible_seeds(rng: tuple[int, int], n: int) -> list[int]:
    rows = sorted(load(RES / "v23_eligibility.jsonl.gz"), key=lambda r: r["seed"])
    seeds = [r["seed"] for r in rows if rng[0] <= r["seed"] < rng[1] and r["eligible"]]
    scanned = {r["seed"] for r in rows}
    if len(seeds) < n and not all(s in scanned for s in range(*rng)):
        raise SystemExit(f"scan {rng[0]}-{rng[1]} first: {len(seeds)} eligible so far, {n} needed")
    return seeds[:n]


# ------------------------------------------------------------------ statistics
def sign_test(d):
    """One-sided sign test that the paired differences d are negative (ties dropped)."""
    w, l_ = int((d < 0).sum()), int((d > 0).sum())
    return w, l_, float(binomtest(w, w + l_, 0.5, alternative="greater").pvalue) if w + l_ else 1.0


def scen(rows, arm, metric="sse", ld=30):
    """One value per scenario: the mean over issue times."""
    if metric == "sse":
        f = lambda r, t: r[f"{arm}@{t}+{ld}:sse_m2"] / max(r[f"{arm}@{t}+{ld}:true_m2"], 1.0)  # noqa: E731
    else:
        f = lambda r, t: r[f"{arm}@{t}:{metric}"]  # noqa: E731
    return np.array([np.mean([f(r, t) for t in ISSUES]) for r in rows])


def reduction(a, b, n_boot=5000, seed=0):
    """1 - median(a)/median(b), with a 95 % cluster-bootstrap interval over scenarios."""
    rng = np.random.default_rng(seed)
    pt = 1 - np.median(a) / np.median(b)
    bs = [1 - np.median(a[i]) / np.median(b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))]
    return float(pt), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def compare(rows, a, b, ld=30):
    d = scen(rows, a, ld=ld) - scen(rows, b, ld=ld)
    w, l_, p = sign_test(d)
    red, ci = reduction(scen(rows, a, ld=ld), scen(rows, b, ld=ld))
    return {"wins": w, "losses": l_, "ties": int((d == 0).sum()), "p": p, "reduction": red, "ci95": ci}


def e60_rho(rows) -> np.ndarray:
    """Per scenario: mean over cycles that matter of Spearman rho(dV, realised reduction)."""
    out = []
    for r in rows:
        rhos = []
        for t in (15, 20, 25, 30, 35, 40):
            k = f"T@{t}:e60_realised_m2"
            if k in r and np.ptp(r[f"T@{t}:dv_m2"]) > 0 and np.ptp(r[k]) > 0:
                rhos.append(spearmanr(r[f"T@{t}:dv_m2"], r[k])[0])
        if rhos:
            out.append(float(np.mean(rhos)))
    return np.array(out)


def tie_share(rows, arm):
    n = tie = 0
    for r in rows:
        for j, t in enumerate((15, 20, 25, 30, 35, 40)):
            if r["cover"][j] < MATTER_COVER:
                n += 1
                tie += bool(r[f"{arm}@{t}:tie"])
    return tie / max(n, 1)


# ------------------------------------------------------------------ commands
def scan(lo: int, hi: int):
    _append(RES / "v23_eligibility.jsonl.gz", _elig_job, [(s,) for s in range(lo, hi)])
    rows = [r for r in load(RES / "v23_eligibility.jsonl.gz") if lo <= r["seed"] < hi]
    k = sum(r["eligible"] for r in rows)
    print(f"{lo}-{hi}: {k} of {len(rows)} eligible ({k / max(len(rows), 1):.0%})")


def screen(n_cand: int):
    seeds = eligible_seeds(SCREEN_RANGE, N_SCREEN)
    _append(RES / f"v23_screen_c{n_cand}.jsonl.gz", _arm_job, [(s, n_cand, ARMS, False) for s in seeds])


def screen_report():
    lines = ["# v2.3 screening (eligible screening seeds)", ""]
    best = {}
    for c in (8, 12):
        rows = load(RES / f"v23_screen_c{c}.jsonl.gz")
        if not rows:
            continue
        cmp = {f"T<{b}": compare(rows, "T", b) for b in ("B", "H", "R")}
        cmp["H<B"], cmp["R<B"] = compare(rows, "H", "B"), compare(rows, "R", "B")
        best[c] = cmp["T<B"]["reduction"]
        lines += [f"## C = {c} ({len(rows)} scenarios)", "", "| pair (+30 min) | wins:losses (ties) | p | median reduction [95 % CI] |",
                  "|---|---|---|---|"]
        for k, v in cmp.items():
            lines.append(f"| {k} | {v['wins']}:{v['losses']} ({v['ties']}) | {v['p']:.3g} | "
                         f"{v['reduction']:+.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}] |")
        secs = {a: np.median([r[f"{a}:sec"] for r in rows]) for a in ARMS}
        lines += ["", "Median seconds per arm: " + ", ".join(f"{a} {s:.0f}" for a, s in secs.items()),
                  f"Tie rule in cycles that matter: H {tie_share(rows, 'H'):.0%}, T {tie_share(rows, 'T'):.0%}", ""]
    if len(best) == 2:
        pick = 8 if abs(best[8] - best[12]) < 0.02 else max(best, key=best.get)
        lines.append(f"**Rule of §7:** C = {pick} (T vs B median reduction: C=8 {best[8]:+.1%}, C=12 {best[12]:+.1%}).")
    (RES / "v23_screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def heldout(e60: bool = False):
    if FROZEN_CAND is None:
        raise SystemExit("FROZEN_CAND is not set: the protocol commit must come first (design doc §8)")
    seeds = eligible_seeds(HELDOUT_RANGE, N_HELDOUT)
    if e60:
        _append(RES / "v23_e60_runs.jsonl.gz", _arm_job, [(s, FROZEN_CAND, ("T",), True) for s in seeds[:N_E60]])
    else:
        _append(RES / "v23_heldout_runs.jsonl.gz", _arm_job, [(s, FROZEN_CAND, ARMS, False) for s in seeds])


def report():
    rows = load(RES / "v23_heldout_runs.jsonl.gz")
    scanned = [r for r in load(RES / "v23_eligibility.jsonl.gz") if HELDOUT_RANGE[0] <= r["seed"] < HELDOUT_RANGE[1]]
    last = max(r["seed"] for r in rows)
    scanned = [r for r in scanned if r["seed"] <= last]
    k = sum(r["eligible"] for r in scanned)
    out = {"n": len(rows), "eligible_share": k / len(scanned), "eligible_ci95": wilson(k, len(scanned))}
    for a, b in (("T", "B"), ("T", "H"), ("T", "R"), ("H", "B"), ("R", "B")):
        for ld in LEADS:
            out[f"{a}<{b}+{ld}"] = compare(rows, a, b, ld)
    sh = np.array([r["shift"] for r in rows])
    dif = []
    rng = np.random.default_rng(0)
    tb, bb = scen(rows, "T"), scen(rows, "B")
    point = (1 - np.median(tb[sh]) / np.median(bb[sh])) - (1 - np.median(tb[~sh]) / np.median(bb[~sh]))
    i_s, i_n = np.where(sh)[0], np.where(~sh)[0]
    for _ in range(5000):
        s_, n_ = rng.choice(i_s, len(i_s)), rng.choice(i_n, len(i_n))
        dif.append((1 - np.median(tb[s_]) / np.median(bb[s_])) - (1 - np.median(tb[n_]) / np.median(bb[n_])))
    out["E59"] = {"diff": float(point), "ci95": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))],
                  "n_shift": int(sh.sum()), "n_noshift": int((~sh).sum())}
    rho = e60_rho(load(RES / "v23_e60_runs.jsonl.gz"))
    out["E60"] = {"n": len(rho), "median_rho": float(np.median(rho)) if len(rho) else None,
                  "sign": sign_test(-rho) if len(rho) else None}
    wt, wb = scen(rows, "T", "wind_err"), scen(rows, "B", "wind_err")
    out["E61"] = {"ratio": float(np.median(wt) / np.median(wb))}
    out["tie_share_in_matter_cycles"] = {"H": tie_share(rows, "H"), "T": tie_share(rows, "T")}
    cyc = (15, 20, 25, 30, 35, 40)
    out["D1_cycles_with_extinguished_members"] = {a: sum(r[f"{a}@{t}:n_out"] > 0 for r in rows for t in cyc) for a in ARMS}
    out["D1_plan_fallbacks"] = {a: sum(bool(r[f"{a}@{t}:plan_fallback"]) for r in rows for t in cyc) for a in ARMS}
    out["arc_m_median"] = {a: float(np.median([r[f"{a}@{t}:arc_m"] for r in rows for t in (20, 25, 30, 35, 40)]))
                           for a in ARMS}
    rho_ok = out["E60"]["median_rho"] is not None
    v = [("E56", out["T<B+30"]["p"] < 0.05), ("E57", out["T<H+30"]["p"] < 0.05),
         ("E58", out["T<R+30"]["ci95"][0] <= 0 <= out["T<R+30"]["ci95"][1]),
         ("E59", out["E59"]["ci95"][0] <= 0),
         ("E60", rho_ok and out["E60"]["sign"][2] < 0.05 and out["E60"]["median_rho"] < 0.3),
         ("E61", out["E61"]["ratio"] <= 1.1), ("E62", out["R<B+30"]["p"] < 0.05)]
    out["verdicts"] = dict(v)
    out["adopt_T"] = bool(out["T<B+30"]["p"] < 0.05 and out["T<H+30"]["p"] < 0.05 and out["T<R+30"]["p"] < 0.05
                          and rho_ok and out["E60"]["median_rho"] >= 0.3 and out["E61"]["ratio"] <= 1.1)
    out["adopt_R_over_B"] = bool(out["R<B+30"]["p"] < 0.05)
    (RES / "v23_heldout.json").write_text(json.dumps(out, indent=1, default=_json))
    print(json.dumps(out, indent=1, default=_json))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--range", nargs=2, type=int, required=True)
    s = sub.add_parser("screen")
    s.add_argument("--cand", type=int, choices=(8, 12), required=True)
    for name in ("screen-report", "heldout", "e60", "report"):
        sub.add_parser(name)
    a = ap.parse_args()
    if a.cmd == "scan":
        scan(*a.range)
    elif a.cmd == "screen":
        screen(a.cand)
    elif a.cmd == "screen-report":
        screen_report()
    elif a.cmd == "heldout":
        heldout()
    elif a.cmd == "e60":
        heldout(e60=True)
    else:
        report()


if __name__ == "__main__":
    main()
