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
from scipy.stats import binomtest
from v12 import decide, evaluate, sprt_for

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


# ------------------------------------------------------------------ held-out
AREA_WORLDS = ("E0", "A5", "A10", "A15", "J10", "D10")


def arms():
    op = json.loads((RES / "v26_select.json").read_text())
    out = {"N0": ("N", PUBLISHED)}
    out |= {{"N": "N*", "T": "T"}[v] + ("" if name == "area" else "w"): (v, op[f"{v}|{name}"])
            for name in SETS for v in TESTS if f"{v}|{name}" in op}
    return out


def _online_job(args):
    arm, w, fam, seed, test, a_, b_ = args
    cfg, base = FAMILIES[fam]
    r = run_decision_mission(cfg, "M3", base, seed, sprt=sprt_for(RULE, a_, b_), georef=WORLDS[w],
                             offset_model=TESTS[test])
    return {"v": arm, "w": w, "f": fam, "s": seed, "d": r.decision,
            "t": None if r.decision == "UNDECIDED" else r.t_decision_min, "ok": r.alert_correct,
            "gv": r.geofence_violations, "rtb": bool(r.returned_to_base)}


def cmd_heldout(a):
    jobs = []
    for arm, (test, op) in arms().items():
        worlds = ("M10",) if arm.endswith("w") else (*AREA_WORLDS, "M10")
        jobs += [(arm, w, f, s, test, op["a"], op["b"]) for w in worlds for f, ss in SEEDS["heldout"].items() for s in ss]
    run_jobs(_online_job, jobs, RES / "v26_heldout.jsonl", k_sweep)


def cmd_report(a):
    rows = read("v26_heldout")
    A = arms()
    by = {}
    for r in rows:
        by.setdefault((r["v"], r["w"], r["f"]), {})[r["s"]] = r
    rng = np.random.default_rng(0)

    def t_alert(r):
        return r["t"] if r["d"] == "ALERT" else np.inf

    S = {}
    for (v, w) in dict.fromkeys((r["v"], r["w"]) for r in rows):
        B, slow = list(by[v, w, "B"].values()), list(by[v, w, "S"].values())
        F = [*by[v, w, "A"].values(), *by[v, w, "C"].values()]
        n = {f: len(by[v, w, f]) for f in SEEDS["heldout"]}
        assert n == {f: len(s) for f, s in SEEDS["heldout"].items()}, (v, w, n)
        S[v, w] = {
            "fa": rate(sum(r["d"] == "ALERT" for r in B), len(B)),
            "u_b": sum(r["d"] == "UNDECIDED" for r in B) / len(B),
            "clr_fast": sum(r["d"] == "CLEAR" for r in F), "clr_slow": sum(r["d"] == "CLEAR" for r in slow),
            "u_fast": sum(r["d"] == "UNDECIDED" for r in F), "u_slow": sum(r["d"] == "UNDECIDED" for r in slow),
            "wrong": sum(r["d"] == "ALERT" and not r["ok"] for r in F + slow),
            "t_fast": med_ci([r["t"] for r in F if r["d"] == "ALERT" and r["ok"]], rng),
            "t_slow": float(np.median([t_alert(r) for r in slow])),
            "t_clear": med_ci([r["t"] for r in B if r["d"] == "CLEAR"], rng),
            "gv": sum(r["gv"] for r in B + F + slow), "rtb": sum(r["rtb"] for r in B + F + slow),
            "n": len(B) + len(F) + len(slow)}

    def paired_slow(x, y, w):
        d = np.array([(t_alert(by[x, w, "S"][s]), t_alert(by[y, w, "S"][s])) for s in SEEDS["heldout"]["S"]])
        win, lose = int((d[:, 0] < d[:, 1]).sum()), int((d[:, 0] > d[:, 1]).sum())
        return win, lose, float(binomtest(win, win + lose, 0.5, alternative="greater").pvalue)

    L = ["# v2.6 part A, held-out: the confirmation test under georeferencing error", "",
         "Generated by `experiments/v26.py report`; worlds, tests and expectations in "
         "`docs/design/v2.6-georeferencing.md`. Simulation. 1000 decoy, 1000 fast-fire and 500 slow-fire missions "
         "per row, decisions on-line. Thresholds: "
         + "; ".join(f"{v} {op['a']:g} / {op['b']:g}" for v, (_, op) in A.items())
         + ". `w` = worst-case operating point. Rates with Clopper-Pearson 95 % intervals.", "",
         "| world | test | false alerts on decoys | decoys undecided | real fires CLEARed, fast / slow | undecided fast / slow | alert in wrong place | fast fires: median min to alert | slow fires: median min to alert | median min to CLEAR a decoy | geofence / returned |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in (*AREA_WORLDS, "M10"):
        for v in A:
            if (v, w) in S:
                e = S[v, w]
                L.append(f"| {w} | {v} | {pct(e['fa'])} | {100 * e['u_b']:.1f} % | {e['clr_fast']} / {e['clr_slow']} | "
                         f"{e['u_fast']} / {e['u_slow']} | {e['wrong']} | {e['t_fast']['median']:.2f} | {e['t_slow']:.2f} | "
                         f"{e['t_clear']['median']:.2f} | {e['gv']} / {e['rtb']} of {e['n']} |")
    L += ["", "## Slow fires, paired (T alerts earlier : later, one-sided sign test)", "",
          "| world | T vs N* | T vs N0 |", "|---|---|---|"]
    for w in (*AREA_WORLDS, "M10"):
        L.append(f"| {w} | " + " | ".join("{}:{}, p = {:.2g}".format(*paired_slow("T", y, w)) for y in ("N*", "N0")) + " |")
    p3 = paired_slow("T", "N*", "A10")
    gap = S["N*", "A10"]["t_slow"] - S["T", "A10"]["t_slow"]
    tot = {v: sum(S[v, w]["clr_fast"] + S[v, w]["clr_slow"] for w in AREA_WORLDS) for v in ("N0", "N*", "T")}
    V = {"G1": (all(S["N0", w]["fa"]["ci95"][0] > 0.05 for w in ("A10", "A15")),
                ", ".join(f"{w} {pct(S['N0', w]['fa'])}" for w in ("A10", "A15"))),
         "G2": (all(S["T", w]["fa"]["p"] <= 0.02 for w in ("E0", "A5", "A10", "J10", "D10")),
                ", ".join(f"{w} {100 * S['T', w]['fa']['p']:.1f} %" for w in ("E0", "A5", "A10", "J10", "D10"))),
         "G3": (p3[2] < 0.01 and gap >= 3.0, f"{p3[0]}:{p3[1]}, p = {p3[2]:.2g}; medians {S['T', 'A10']['t_slow']:.2f} vs "
                                             f"{S['N*', 'A10']['t_slow']:.2f} min"),
         "G4": (all(S["T", w]["t_fast"]["median"] - S["N*", w]["t_fast"]["median"] <= 0.5 for w in ("E0", "A10")),
                ", ".join(f"{w} {S['T', w]['t_fast']['median']:.2f} vs {S['N*', w]['t_fast']['median']:.2f}" for w in ("E0", "A10"))),
         "G5": (tot["T"] <= tot["N*"], f"CLEARed over the area worlds: T {tot['T']}, N* {tot['N*']}, N0 {tot['N0']} (of 9000)"),
         "G6": (all(S["T", w]["u_b"] <= 0.05 and S["T", w]["t_clear"]["median"] - S["N*", w]["t_clear"]["median"] <= 2.0
                    for w in AREA_WORLDS),
                "worst undecided {:.1f} %, worst extra time to CLEAR {:.2f} min".format(
                    100 * max(S["T", w]["u_b"] for w in AREA_WORLDS),
                    max(S["T", w]["t_clear"]["median"] - S["N*", w]["t_clear"]["median"] for w in AREA_WORLDS)))}
    if ("Tw", "M10") in S and ("N*w", "M10") in S:
        x, y = S["Tw", "M10"], S["N*w", "M10"]
        V["G7"] = (S["T", "M10"]["fa"]["p"] > 0.02 and x["fa"]["p"] <= 0.02 and y["fa"]["p"] <= 0.02
                   and y["t_slow"] - x["t_slow"] < 2.0,
                   f"T at the area point {pct(S['T', 'M10']['fa'])}; worst-case points T {pct(x['fa'])}, N* {pct(y['fa'])}; "
                   f"slow medians {x['t_slow']:.2f} vs {y['t_slow']:.2f} min")
    L += ["", "## Expectations", ""] + [f"- {k}: **{'held' if ok else 'not held'}** ({why})" for k, (ok, why) in V.items()]
    adopt = all(V[k][0] for k in ("G2", "G3", "G4", "G5", "G6"))
    L += ["", f"Adoption criterion (G2-G6 all hold): **{'met' if adopt else 'not met'}**."]
    (RES / "v26_heldout.md").write_text("\n".join(L) + "\n")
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
