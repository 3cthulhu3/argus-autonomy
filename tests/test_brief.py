import json

import numpy as np
import pytest

from argus_autonomy.arrival import FireMaps
from argus_autonomy.brief import main, make_brief

CELL = 5.0


def moving_edge(n=80, steps=7):
    rr, cc = np.indices((n, n))
    return FireMaps.build([(cc >= 20) & (cc <= 30 + 3 * k) for k in range(steps)], 4.0 * np.arange(steps), CELL)


def test_assets_are_ranked_and_placed():
    m = moving_edge()
    b = make_brief(m, 6, 12.0, [("behind", 40.0, -200.0), ("ahead", 270.0, -200.0), ("inside", 125.0, -200.0)])
    s = b.summary()
    assert [a["name"] for a in s["assets"]][0] == "inside" and s["assets"][0]["burned"]
    by = {a["name"]: a for a in s["assets"]}
    assert by["ahead"]["p_within_horizon"] > by["behind"]["p_within_horizon"]
    assert by["ahead"]["distance_m"] == pytest.approx((54 - 48) * CELL)
    assert s["ha_at_level"]["0.5"] <= s["ha_at_level"]["0.2"] <= s["ha_at_level"]["0.05"]


def test_p20_time_agrees_with_the_probability():
    m = moving_edge()
    a = make_brief(m, 6, 12.0, [("x", 290.0, -200.0)]).assets[0]
    later = make_brief(m, 6, a["p20_after_min"] * 1.01, [("x", 290.0, -200.0)]).assets[0]
    sooner = make_brief(m, 6, a["p20_after_min"] * 0.99, [("x", 290.0, -200.0)]).assets[0]
    assert later["p_within_horizon"] >= 0.2 > sooner["p_within_horizon"]


def test_asset_outside_the_map_is_an_error():
    with pytest.raises(ValueError):
        make_brief(moving_edge(), 6, 12.0, [("x", 1e6, 0.0)])


@pytest.mark.parametrize("lang", ["en", "de"])
def test_command_line(tmp_path, lang):
    pytest.importorskip("matplotlib")
    m = moving_edge()
    np.savez(tmp_path / "m.npz", burned=m.burned, t_min=m.t_min, cell_m=CELL)
    (tmp_path / "a.csv").write_text("name,east_m,north_m\nPump,290,-200\n")
    main([str(tmp_path / "m.npz"), "--horizon", "12", "--assets", str(tmp_path / "a.csv"), "--out",
          str(tmp_path / "o"), "--lang", lang])
    assert json.loads((tmp_path / "o" / "brief.json").read_text())["assets"][0]["name"] == "Pump"
    assert (tmp_path / "o" / "brief.png").stat().st_size > 10_000
