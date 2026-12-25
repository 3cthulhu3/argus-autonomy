"""v2.6 part B: decision value of short-term arrival forecasts on measured burns
(docs/design/v2.6-arrival-value.md).

    python experiments/v26_value.py run       # every forecast map, reduced to cost tables
    python experiments/v26_value.py report
"""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import v24_wasp as W
from scipy.ndimage import distance_transform_edt
from v24_real import block_bootstrap_median

from argus_autonomy.arrival import FireMaps, forecast

RES = Path(__file__).resolve().parents[1] / "results"
BURNS = ("L2G", "L1G", "L2F")
TESTED = ("L1G", "L2F")
ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)
LEADS = (1, 3)
BUFFERS_M = tuple(float(x) for x in range(0, 601, 6))
CAL_EDGES = (0.0, 0.02, 0.1, 0.3, 0.7, 1.0001)
ARMS = ("PE", "BUF", "BUF*", "EX", "DI", "PI", "dist", "age")


def table(prob: np.ndarray, b: W.Burn, k: int, lead: int) -> dict | None:
    """Everything the report needs from one forecast map: counts, never the map."""
    S = W.scored_cells(b, k, lead, "lineage")
    new = b.burned(k + lead) & S
    if new.sum() < W.MIN_NEW_CELLS:
        return None
    p, y = prob[S], new[S]
    bins = np.digitize(p, CAL_EDGES) - 1
    nb = len(CAL_EDGES) - 1
    return {"new": int(y.sum()), "scored": int(S.sum()),
            "acted": [int((p >= a).sum()) for a in ALPHAS], "caught": [int(y[p >= a].sum()) for a in ALPHAS],
            "cal_n": np.bincount(bins, minlength=nb).tolist(),
            "cal_y": np.bincount(bins, y, minlength=nb).tolist(),
            "cal_p": np.bincount(bins, p, minlength=nb).tolist()}


def physics(name: str, meth: str) -> list[dict]:
    """v2.4's own run, with its scorer swapped for ``table`` (the forecasts are untouched)."""
    rows = []
    original = W.score

    def grab(prob, b, k, lead, excl):
        t = table(prob, b, k, lead) if lead in LEADS else None
        if t is not None:
            rows.append({"burn": name, "arm": meth, "k": k, "lead": lead, **t})
        return original(prob, b, k, lead, excl)
    W.score = grab
    try:
        W.run_burn(name, methods=(meth,), verbose=False)
    finally:
        W.score = original
    return rows


def maps_of(b: W.Burn) -> FireMaps:
    K = len(b.tod)
    lit_later = np.stack([b.root >= j for j in range(K)])     # rooted at or after j: newly lit, not spread
    return FireMaps.build(np.stack([b.burned(k) for k in range(K)]), b.tod / 60.0, W.CELL, b.mask & b.seen, lit_later)


def learned(name: str) -> list[dict]:
    b = W.load_burn(name)
    m = maps_of(b)
    rows = []
    for k in range(b.k0 + 1, len(b.tod) - 1):
        d = distance_transform_edt(~b.burned(k)) * W.CELL
        for lead in LEADS:
            if k + lead >= len(b.tod):
                continue
            hor = (b.tod[k + lead] - b.tod[k]) / 60.0
            for arm in ("dist", "age"):
                t = table(forecast(m, k, hor, arm), b, k, lead)
                if t is not None:
                    rows.append({"burn": name, "arm": arm, "k": k, "lead": lead, "min": hor, **t})
            S = W.scored_cells(b, k, lead, "lineage")
            new = b.burned(k + lead) & S
            if new.sum() < W.MIN_NEW_CELLS:
                continue
            rows.append({"burn": name, "arm": "buffer", "k": k, "lead": lead, "new": int(new.sum()),
                         "acted": [int((d[S] <= x).sum()) for x in BUFFERS_M],
                         "caught": [int((d[new] <= x).sum()) for x in BUFFERS_M]})
    return rows


def _job(j):
    return learned(j[0]) if j[1] == "learned" else physics(*j)


def cmd_run():
    jobs = [(n, m) for n in BURNS for m in ("learned", "EX", "DI", "PI")]
    with ProcessPoolExecutor(2) as ex, gzip.open(RES / "v26_value.jsonl.gz", "wt") as fh:
        for rows in ex.map(_job, jobs):
            for r in rows:
                fh.write(json.dumps(r) + "\n")


def costs(rows: list[dict], burn: str, arm: str, lead: int, ia: int) -> dict[int, float]:
    """{issue pass: cost} of one arm at ALPHAS[ia]."""
    a = ALPHAS[ia]

    def c(r, i):
        return (a * r["acted"][i] + r["new"] - r["caught"][i]) / r["new"]
    buf = [r for r in rows if r["arm"] == "buffer" and r["lead"] == lead]
    if arm == "PE":
        return {r["k"]: 1.0 for r in buf if r["burn"] == burn}
    if arm in ("BUF", "BUF*"):
        train = [n for n in BURNS if (n == burn) == (arm == "BUF*")]
        # best fixed distance: median cost over issue passes, averaged over the training burns
        score = np.mean([np.median([[c(r, i) for i in range(len(BUFFERS_M))] for r in buf if r["burn"] == n], axis=0)
                         for n in train], axis=0)
        i = int(np.argmin(score))
        return {r["k"]: c(r, i) for r in buf if r["burn"] == burn} | {-1: BUFFERS_M[i]}
    return {r["k"]: c(r, ia) for r in rows if r["burn"] == burn and r["arm"] == arm and r["lead"] == lead}


def paired(rows, burn, x, y, lead, ia):
    """cost(y) - cost(x) per common issue pass: positive means x is better."""
    cx, cy = (costs(rows, burn, m, lead, ia) for m in (x, y))
    ks = sorted((set(cx) & set(cy)) - {-1})
    d = np.array([cy[k] - cx[k] for k in ks])
    return (*block_bootstrap_median(d), int((d > 0).sum()), len(d))


def cmd_report():
    with gzip.open(RES / "v26_value.jsonl.gz", "rt") as fh:
        rows = [json.loads(line) for line in fh]
    L = ["# v2.6 part B: decision value on three measured burns", "",
         "Generated by `experiments/v26_value.py report`; definitions and expectations in "
         "`docs/design/v2.6-arrival-value.md`. Exploratory: the burns had been seen before.", ""]
    for lead in LEADS:
        L += [f"## Lead {lead} pass(es), about {4 * lead} min", "",
              "Median relative value V over issue passes (1 perfect, 0 = doing nothing, < 0 harmful).", "",
              "| burn | a = C/L | n | " + " | ".join(ARMS[1:]) + " |", "|---" * (len(ARMS) + 2) + "|"]
        for burn in BURNS:
            for ia, a in enumerate(ALPHAS):
                cells = []
                for arm in ARMS[1:]:
                    c = costs(rows, burn, arm, lead, ia)
                    dist = c.pop(-1, None)
                    v = (1 - np.median(list(c.values()))) / (1 - a)
                    cells.append(f"{v:+.2f}" + (f" ({dist:.0f} m)" if dist is not None else ""))
                L.append(f"| {burn} | {a:g} | {len(c)} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Paired differences, lead 3 (positive: the first arm is cheaper)", "",
          "| comparison | burn | a | median cost difference [95 % block bootstrap] | better in |", "|---|---|---|---|---|"]
    held = {}
    for tag, x, y in (("V1", "age", "PI"), ("V2", "age", "BUF"), ("V3", "age", "dist"),
                      ("", "age", "BUF*"), ("", "age", "EX"), ("", "dist", "PI"), ("", "dist", "BUF"),
                      ("post hoc", "DI", "age"), ("post hoc", "PI", "BUF")):
        for burn in BURNS:
            for a in (0.1, 0.2):
                md, lo, hi, w, n = paired(rows, burn, x, y, 3, ALPHAS.index(a))
                L.append(f"| {tag + ': ' if tag else ''}{x} vs {y} | {burn} | {a:g} | {md:+.2f} [{lo:+.2f}, {hi:+.2f}] | {w}/{n} |")
                if tag in ("V1", "V2", "V3") and burn in TESTED:
                    held.setdefault(tag, []).append(bool(lo > 0))
    L += ["", "## Calibration, lead 3", "",
          "| burn | arm | " + " | ".join(f"{lo:g}-{min(hi, 1):g}" for lo, hi in zip(CAL_EDGES[:-1], CAL_EDGES[1:])) + " |",
          "|---" * (len(CAL_EDGES) + 1) + "|"]
    ok4 = []
    for burn in BURNS:
        for arm in ("age", "DI", "PI"):
            rr = [r for r in rows if r["burn"] == burn and r["arm"] == arm and r["lead"] == 3]
            n, y, p = (np.sum([r[q] for r in rr], axis=0) for q in ("cal_n", "cal_y", "cal_p"))
            L.append(f"| {burn} | {arm} | " + " | ".join(
                f"{pi / ni:.2f} → {yi / ni:.2f}" if ni else "–" for ni, yi, pi in zip(n, y, p)) + " |")
            if arm == "age" and burn in TESTED:
                for i, lo, hi in ((2, 0.05, 0.45), (3, 0.2, 0.8)):
                    ok4.append(None if n[i] == 0 else bool(lo <= y[i] / n[i] <= hi))      # None: no such forecast
    med = {m: np.median([v for k, v in costs(rows, "L1G", m, 3, ALPHAS.index(0.5)).items() if k >= 0]) for m in ARMS}
    verdict = {t: all(v) for t, v in held.items()} | {"V4": None if None in ok4 else all(ok4), "V5": all(med[m] >= 1 for m in ARMS if m != "BUF*")}
    L += ["", "Each cell: mean forecast → observed share burned.", "", "## Expectations", ""]
    L += [f"- {t}: " + ("held" if v else "not held" if v is not None else
                        f"not decided: one of the four cells is empty (no such forecast was issued); "
                        f"{sum(x is True for x in ok4)} of the other {sum(x is not None for x in ok4)} are inside their range")
          for t, v in sorted(verdict.items())]
    (RES / "v26_value.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    {"run": cmd_run, "report": cmd_report}[ap.parse_args().cmd]()
