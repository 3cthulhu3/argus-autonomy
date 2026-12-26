"""From fire maps to a one-page brief: which ground, which assets, by when.

    argus-brief maps.npz --horizon 15 --assets assets.csv --out brief/ --lang de

``maps.npz``: ``burned`` (T, n, m) booleans, oldest map first, row 0 in the north; ``t_min`` (T,)
map times in minutes; ``cell_m``; optionally ``valid`` (n, m) and ``unknown`` (T, n, m), see
``arrival.FireMaps``. ``assets.csv``: header ``name,east_m,north_m``, metres from the north-west
corner of the map (north is negative going down).

The brief states what the forecast is: the fire's own recent behaviour, projected. It knows no
wind change, no fuel change and no suppression, and it says so on the page.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .arrival import Curves, FireMaps, front_geometry, learn

LEVELS = (0.5, 0.2, 0.05)          # likely / possible / cannot be excluded
MAX_QUOTED_MIN = 30.0             # arrival times later than this are not quoted: the forecast was tested to ~12 min

TEXT = {
    "en": {"title": "Fire arrival, next {h:g} min", "burned": "burned", "moving": "front moved since last map",
           "stalled": "front has not moved", "p": "≥ {p:.0%} chance within {h:g} min", "asset": "asset",
           "dist": "distance", "chance": "chance in {h:g} min", "earliest": "20 % by", "min": "min",
           "late": "later than {m:.0f} min", "gone": "already burned",
           "buf": "Buffer speed (20 % level): moving front {a:.1f} m/min, stalled front {b:.1f} m/min",
           "note": "Projects the fire's own last {n} maps. Does not know: wind or fuel changes, new ignitions, "
                   "suppression.\nResearch prototype. Not for operational use.", "map": "map at t = {t:.0f} min, ground burned so far {ha:.0f} ha"},
    "de": {"title": "Feuerankunft, nächste {h:g} min", "burned": "verbrannt",
           "moving": "Front seit letzter Karte vorgerückt", "stalled": "Front steht",
           "p": "≥ {p:.0%} Wahrscheinlichkeit in {h:g} min", "asset": "Objekt", "dist": "Abstand",
           "chance": "in {h:g} min", "earliest": "20 % ab", "min": "min", "late": "später als {m:.0f} min", "gone": "bereits verbrannt",
           "buf": "Puffertempo (20-%-Stufe): bewegte Front {a:.1f} m/min, stehende Front {b:.1f} m/min",
           "note": "Schreibt das Verhalten der letzten {n} Karten fort. Kennt nicht: Wind- oder Brennstoffwechsel, "
                   "neue Zündungen, Löschmaßnahmen.\nForschungsprototyp. Nicht für den Einsatz.",
           "map": "Karte bei t = {t:.0f} min, bisher verbrannt {ha:.0f} ha"},
}


@dataclass
class Brief:
    maps: FireMaps
    k: int
    horizon_min: float
    prob: np.ndarray
    curves: Curves
    front_age: np.ndarray            # age class on burned cells next to unburned ground, -1 elsewhere
    assets: list[dict]

    def summary(self) -> dict:
        c = self.maps.cell_m ** 2 / 1e4
        out = ~self.maps.burned[self.k] & self.maps.valid
        return {"map_min": float(self.maps.t_min[self.k]), "maps_used": self.k + 1, "horizon_min": self.horizon_min,
                "burned_ha": float((self.maps.burned[self.k] & self.maps.valid).sum() * c),
                "expected_new_ha": float(self.prob[out].sum() * c),
                "ha_at_level": {f"{p:g}": float((self.prob[out] >= p).sum() * c) for p in LEVELS},
                "buffer_speed_m_min": {f"{p:g}": dict(zip(("moving", "slowing", "stalled"),
                                                          map(float, self.curves.buffer_speed(p)))) for p in LEVELS},
                "assets": self.assets}


def make_brief(maps: FireMaps, k: int, horizon_min: float, assets: list[tuple[str, float, float]]) -> Brief:
    d, age = front_geometry(maps, k)
    curves = learn(maps, k, "age")
    b = maps.burned[k]
    prob = np.where(b, 1.0, curves.probability(d, age, horizon_min))
    pad = np.pad(b, 1, constant_values=True)
    front = b & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    own = np.digitize(k - np.argmax(maps.burned[: k + 1], axis=0), (1, 3), right=True)
    speed20 = curves.buffer_speed(0.2)
    rows = []
    for name, east, north in assets:
        r, c = int(-north // maps.cell_m), int(east // maps.cell_m)
        if not (0 <= r < b.shape[0] and 0 <= c < b.shape[1]):
            raise ValueError(f"asset {name!r} lies outside the map")
        s = speed20[age[r, c]]
        rows.append({"name": name, "east_m": east, "north_m": north, "distance_m": float(d[r, c]),
                     "p_within_horizon": float(prob[r, c]),
                     "burned": bool(b[r, c]),
                     "p20_after_min": 0.0 if b[r, c] else (float(d[r, c] / s) if s > 0 else None)})
    rows.sort(key=lambda a: -a["p_within_horizon"])
    return Brief(maps, k, horizon_min, prob, curves, np.where(front, own, -1), rows)


def render(brief: Brief, path: str | Path, lang: str = "en", crop_m: float = 150.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    T, m, h = TEXT[lang], brief.maps, brief.horizon_min
    b, p = m.burned[brief.k] & m.valid, np.where(m.valid, brief.prob, 0)
    show = b | (p >= LEVELS[-1])
    rr, cc = np.where(show)
    pad = int(crop_m / m.cell_m)
    r0, r1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, b.shape[0])
    c0, c1 = max(cc.min() - pad, 0), min(cc.max() + pad + 1, b.shape[1])
    img = np.zeros(b.shape, int)
    for i, lv in enumerate(reversed(LEVELS)):
        img[(p >= lv) & ~b] = i + 1
    img[b] = 4
    colors = ["#f6f4ee", "#fbe3b5", "#f5b56b", "#e4703a", "#4a4a4a"]
    ext = (c0 * m.cell_m, c1 * m.cell_m, -r1 * m.cell_m, -r0 * m.cell_m)
    fig = plt.figure(figsize=(8.27, 11.0), dpi=150)
    ax = fig.add_axes([0.09, 0.36, 0.86, 0.55])
    ax.imshow(img[r0:r1, c0:c1], cmap=ListedColormap(colors), vmin=0, vmax=4, extent=ext, interpolation="nearest")
    for cls, col, ms in (((0,), "#d4001a", 3.0), ((1, 2), "#2f6fb0", 2.0)):
        r, c = np.where(np.isin(brief.front_age, cls) & m.valid)
        ax.plot((c + 0.5) * m.cell_m, -(r + 0.5) * m.cell_m, "s", ms=ms, color=col, mew=0, ls="")
    for i, a in enumerate(brief.assets):
        ax.plot(a["east_m"], a["north_m"], "o", ms=13, mfc="white", mec="black", mew=1.3)
        ax.text(a["east_m"], a["north_m"], str(i + 1), ha="center", va="center", fontsize=8, weight="bold")
    ax.set(xlim=ext[:2], ylim=ext[2:], aspect="equal", xlabel="E (m)", ylabel="N (m)")
    fig.text(0.09, 0.955, T["title"].format(h=h), fontsize=18, weight="bold")
    fig.text(0.09, 0.932, T["map"].format(t=m.t_min[brief.k], ha=brief.summary()["burned_ha"]), fontsize=10, color="#555555")
    handles = [Patch(color=colors[3 - i], label=T["p"].format(p=lv, h=h)) for i, lv in enumerate(LEVELS)]
    handles += [Patch(color=colors[4], label=T["burned"]), Patch(color="#d4001a", label=T["moving"]),
                Patch(color="#2f6fb0", label=T["stalled"])]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, 0.325), ncol=2, frameon=False, fontsize=9.5)
    y = 0.225
    if brief.assets:
        xs = (0.09, 0.42, 0.57, 0.74)
        for x, s in zip(xs, (T["asset"], T["dist"], T["chance"].format(h=h), T["earliest"])):
            fig.text(x, y, s, fontsize=9.5, color="#555555")
        for i, a in enumerate(brief.assets):
            y -= 0.021
            t = a["p20_after_min"]
            when = (T["gone"] if a["burned"] else T["late"].format(m=MAX_QUOTED_MIN)
                    if t is None or t > MAX_QUOTED_MIN else f"{t:.0f} {T['min']}")
            for x, s in zip(xs, (f"{i + 1}  {a['name']}", f"{a['distance_m']:.0f} m", f"{a['p_within_horizon']:.0%}", when)):
                fig.text(x, y, s, fontsize=10.5)
    v = brief.curves.buffer_speed(0.2)
    fig.text(0.09, 0.075, T["buf"].format(a=v[0], b=v[2]), fontsize=9.5)
    fig.text(0.09, 0.032, T["note"].format(n=brief.k + 1), fontsize=8.5, color="#555555", linespacing=1.5)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="One-page fire-arrival brief from a sequence of burned-ground maps.")
    ap.add_argument("maps")
    ap.add_argument("--horizon", type=float, required=True, help="minutes")
    ap.add_argument("--map", type=int, default=-1, help="index of the map to issue from (default: the last)")
    ap.add_argument("--assets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", choices=sorted(TEXT), default="en")
    a = ap.parse_args(argv)
    z = np.load(a.maps)
    maps = FireMaps.build(z["burned"], z["t_min"], float(z["cell_m"]), z["valid"] if "valid" in z else None,
                          z["unknown"] if "unknown" in z else None)
    assets = []
    if a.assets:
        with open(a.assets, newline="", encoding="utf-8") as fh:
            assets = [(r["name"], float(r["east_m"]), float(r["north_m"])) for r in csv.DictReader(fh)]
    k = a.map if a.map >= 0 else len(maps.t_min) + a.map
    brief = make_brief(maps, k, a.horizon, assets)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(brief.summary(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    render(brief, out / "brief.png", a.lang)
    print(f"wrote {out / 'brief.json'} and {out / 'brief.png'}")


if __name__ == "__main__":
    main()
