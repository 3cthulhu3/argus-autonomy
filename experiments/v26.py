"""v2.6: the confirmation test under georeferencing error (docs/design/v2.6-georeferencing.md).

    python experiments/v26.py screen --n 200      # screening seeds, design choices
    python experiments/v26.py sweep               # selection seeds, both tests, selection worlds
    python experiments/v26.py select              # one operating point per test over all selection worlds
    python experiments/v26.py heldout             # fresh seeds, on-line, all worlds
    python experiments/v26.py report

Tests: N = the published v1.2b test (D5), which assumes perfectly placed looks;
       T = the same test with the offset of each look integrated out (georef.OffsetTest).
Worlds: see WORLDS. sigma is per axis; "drift" is a Gauss-Markov process.
"""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from run_decoy_benchmark import med_ci, pct, rate
from run_sweep import GRID
from v12 import decide, evaluate, p2, sprt_for

from argus_autonomy import NOMINAL
from argus_autonomy.decision import run_decision_mission
from argus_autonomy.detection import slow_fire
from argus_autonomy.georef import GeorefError, OffsetModel

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def world(sigma_m: float, drift_share: float, tau_s: float, mixing: str) -> GeorefError:
    return GeorefError(sigma_m * np.sqrt(1 - drift_share), sigma_m * np.sqrt(drift_share), tau_s, mixing)


WORLDS = {
    "E0": world(0.0, 0.5, 60.0, "area"),        # perfect georeferencing (the v1.x world)
    "A5": world(5.0, 0.5, 60.0, "area"),
    "A10": world(10.0, 0.5, 60.0, "area"),
    "A15": world(15.0, 0.5, 60.0, "area"),
    "M5": world(5.0, 0.5, 60.0, "max"),
    "M10": world(10.0, 0.5, 60.0, "max"),
    "J10": world(10.0, 0.0, 60.0, "area"),      # attitude jitter only
    "D10": world(10.0, 1.0, 300.0, "area"),     # slow GNSS drift only
}
# one estimator configuration for every world: the drone does not know which world it is in
BELIEF = OffsetModel(sigma_m=10.0, drift_share=0.5, tau_s=60.0, track=True)
TESTS = {"N": None, "T": BELIEF}
SCREENED = {"T15": replace(BELIEF, sigma_m=15.0)}         # screening only (design note, section 4)
RULE = "D5"
FAMILIES = {"B": (NOMINAL, "B"), "A": (NOMINAL, "A"), "C": (NOMINAL, "C"),
            "S": (slow_fire(NOMINAL), "C")}     # S: family C with a head at ~2 m/min, one growth step per 10 min
SEEDS = {
    "screen": {"B": range(120000, 121000), "A": range(120000, 120500), "C": range(120000, 120500), "S": range(120500, 121000)},
    "select": {"B": range(130000, 131000), "A": range(130000, 130500), "C": range(130000, 130500), "S": range(130500, 131000)},
    "heldout": {"B": range(140000, 141000), "A": range(140000, 140500), "C": range(140000, 140500), "S": range(140500, 141000)},
}
PUBLISHED = {"a": 6.0, "b": -15.0}              # RECOMMENDED["NOMINAL"], v1.2b


def _sweep_job(args):
    test, w, fam, seed = args
    cfg, base = FAMILIES[fam]
    r = run_decision_mission(cfg, "M3", base, seed, sprt=sprt_for(RULE), sweep=True, alert_levels=GRID,
                             georef=WORLDS[w], offset_model=(TESTS | SCREENED)[test])
    llr = np.array([l for _, l, _ in r.trace])
    tick = np.array([t for t, _, _ in r.trace])
    gate = np.array([g for _, _, g in r.trace], bool)
    ta, tb = [], []
    for lvl in GRID:
        i = np.flatnonzero(llr >= lvl)
        ta.append(int(tick[i[0]]) if i.size else -1)
        j = np.flatnonzero((llr <= -lvl) & gate)
        tb.append(int(tick[j[0]]) if j.size else -1)
    ok = [r.crossings[l][1] if l in r.crossings else None for l in GRID]
    return {"v": test, "w": w, "f": fam, "s": seed, "ta": ta, "tb": tb, "ok": ok,
            "gv": r.geofence_violations, "rtb": bool(r.returned_to_base)}


def run_jobs(fn, jobs, path, key, workers=2):
    """Resumable: finished rows are kept; a torn last line is an error, not a silent gap."""
    done = set()
    if path.exists():
        with open(path) as fh:
            done = {key(json.loads(line)) for line in fh}
    todo = [j for j in jobs if tuple(j[:4]) not in done]
    print(f"{path.name}: {len(done)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(path, "a") as fh:
        for i, row in enumerate(ex.map(fn, todo, chunksize=8)):
            fh.write(json.dumps(row, default=float) + "\n")
            if i % 500 == 0:
                fh.flush()
                print(f"  {i}/{len(todo)}", flush=True)


def k_sweep(r):
    return (r["v"], r["w"], r["f"], r["s"])


def cmd_screen(a):
    seeds = {f: list(s)[: a.n if f == "B" else a.n // 2] for f, s in SEEDS["screen"].items()}
    jobs = [(v, w, f, s) for w in a.worlds for v in a.tests for f, ss in seeds.items() for s in ss]
    run_jobs(_sweep_job, jobs, RES / "v26_screen.jsonl", k_sweep)


def show(path):
    rows = [json.loads(l) for l in open(path)]
    for w in dict.fromkeys(r["w"] for r in rows):
        for v in dict.fromkeys(r["v"] for r in rows):
            rs = [r for r in rows if r["w"] == w and r["v"] == v]
            for a, b in ((6.0, -15.0), (10.0, -15.0), (15.0, -15.0), (20.0, -15.0), (30.0, -15.0)):
                ia, ib = GRID.index(a), GRID.index(-b)
                e = evaluate([r for r in rs if r["f"] != "S"], ia, ib)
                sl = [decide(r, ia, ib) for r in rs if r["f"] == "S"]
                sl = {d: sum(x[0] == d for x in sl) for d in ("ALERT", "CLEAR", "UNDECIDED")} | {
                    "t": np.median([x[1] if x[0] == "ALERT" else np.inf for x in sl] or [np.nan])}
                print(w, v, a, b, "FA", e["P_FA"]["k"], "undB", e["P_U_B"]["k"], "/", e["P_FA"]["n"], "miss",
                      e["fire_cleared"]["k"], "wrong", e["fire_alert_wrong_place"]["k"], "und", e["P_U_fire"]["k"], "/",
                      e["fire_cleared"]["n"], f"tal {e['t_alert_median']:.2f} tcl {e['t_clear_median']:.2f} | slow", sl)


# ------------------------------------------------------------------ selection
SETS = {"area": ("E0", "A10"), "worst": ("E0", "A10", "M10")}
MAX_FA, MAX_U_B, MAX_U_FIRE = 0.02, 0.05, 0.03


def cmd_sweep(a):
    jobs = [(v, w, f, s) for w in SETS["worst"] for v in TESTS for f, ss in SEEDS["select"].items() for s in ss]
    run_jobs(_sweep_job, jobs, RES / "v26_sweep.jsonl", k_sweep)


def read(name):
    with gzip.open(RES / f"{name}.jsonl.gz", "rt") as fh:
        return [json.loads(line) for line in fh]


def cell(rows, ia, ib):
    e = evaluate([r for r in rows if r["f"] != "S"], ia, ib)
    slow = [decide(r, ia, ib) for r in rows if r["f"] == "S"]
    e["slow_cleared"] = sum(d == "CLEAR" for d, _, _ in slow)
    e["slow_undecided"] = sum(d == "UNDECIDED" for d, _, _ in slow)
    e["slow_n"] = len(slow)
    e["t_slow"] = float(np.median([t if d == "ALERT" else np.inf for d, t, _ in slow]))
    return e


def cmd_select(a):
    rows = read("v26_sweep")
    out, L = {}, ["# v2.6 selection of operating points", "",
                  "Generated by `experiments/v26.py select`; rule in `docs/design/v2.6-georeferencing.md`, section 5.", "",
                  "| set | test | feasible pairs | a / b | world | false alerts | undecided B / fast | CLEARed fast / slow | alert fast | alert slow | CLEAR |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
    by = {(v, w): [r for r in rows if r["v"] == v and r["w"] == w] for v in TESTS for w in SETS["worst"]}
    grid = {(v, w, ia, ib): cell(by[v, w], ia, ib) for v, w in by for ia in range(len(GRID)) for ib in range(len(GRID))}
    for name, worlds in SETS.items():
        for v in TESTS:
            ok = []
            for ia, a_ in enumerate(GRID):
                for ib, b_ in enumerate(GRID):
                    es = [grid[v, w, ia, ib] for w in worlds]
                    if all(e["P_FA"]["ci95"][1] <= MAX_FA and e["P_U_B"]["p"] <= MAX_U_B
                           and e["P_U_fire"]["p"] <= MAX_U_FIRE for e in es):
                        ok.append(((sum(e["fire_cleared"]["k"] + e["slow_cleared"] for e in es), -b_,
                                    float(np.mean([e["t_slow"] for e in es])),
                                    float(np.mean([e["t_alert_median"] for e in es])), a_), ia, ib))
            if not ok:
                L.append(f"| {name} | {v} | 0 | infeasible | | | | | | | |")
                continue
            _, ia, ib = min(ok)
            out[f"{v}|{name}"] = {"a": GRID[ia], "b": -GRID[ib], "n_feasible": len(ok)}
            for w in worlds:
                e = grid[v, w, ia, ib]
                L.append(f"| {name} | {v} | {len(ok)} | {GRID[ia]:g} / {-GRID[ib]:g} | {w} | {pct(e['P_FA'])} | "
                         f"{e['P_U_B']['k']} / {e['P_U_fire']['k']} | {e['fire_cleared']['k']} / {e['slow_cleared']} | "
                         f"{e['t_alert_median']:.2f} | {e['t_slow']:.2f} | {e['t_clear_median']:.2f} |")
    (RES / "v26_select.json").write_text(json.dumps(out, indent=1) + "\n")
    (RES / "v26_select.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("screen", "sweep", "select", "heldout", "report", "show"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--worlds", nargs="+", default=["E0", "A10", "M10"])
    ap.add_argument("--tests", nargs="+", default=list(TESTS))
    a = ap.parse_args()
    if a.cmd == "show":
        show(RES / "v26_screen.jsonl")
    else:
        globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
