"""v2.5 frozen test on plots: truth rule, units, gaps, interval, and the path from frames to a verdict."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import v25_flame3 as f  # noqa: E402

PX, CELL_PX = 0.25, 4


def plot(seed=0, size_m=48, rate=1.0, minutes=45, stop=True, gap=None):
    """Line fire across a plot; half of the 8 m strips stop at a random time and cool, the others keep moving."""
    g = np.random.default_rng(seed)
    n = int(size_m / PX)
    y = (np.arange(n) + 0.5) * PX
    strip = (y // 8).astype(int)
    t_stop = np.full(strip.max() + 1, np.inf)
    if stop:
        q = g.permutation(len(t_stop))[:len(t_stop) // 2]
        t_stop[q] = g.uniform(6, 15, len(q))
    arr = np.maximum((y[:, None] - 5) / rate, 0) + g.uniform(0, 0.3, (n, n))
    arr = np.where(arr > t_stop[strip][None, :], np.inf, arr) * 60
    t = np.arange(0, minutes * 60, 10.0)
    if gap:
        t = t[(t < gap[0]) | (t > gap[1])]
    age = t[:, None, None] - arr[None].astype(np.float32)
    temp = np.where(age < 0, 25, np.where(age < 25, 600, 25 + 275 * np.exp(-np.maximum(age - 25, 0) / 90)))
    return temp.astype(np.float32), t, np.ones((n, n), bool), arr


def ready(**kw):
    temp, t, valid, _ = plot(**kw)
    arr, c, whole = f.reduce_plot(temp, t, PX, valid)
    return dict(arr=arr, temp=c, whole=whole, t=t)


def test_published_calibration_is_applied_to_raw_counts():
    dn = (155 - f.DN_OFFSET) / f.DN_SCALE
    assert f.to_celsius(np.array([dn]), "dn")[0] == pytest.approx(155)
    assert f.to_celsius(np.array([155.0]), "c")[0] == 155


def test_a_sliver_of_flame_does_not_burn_a_cell():
    temp = np.full((4, 8, 8), 25.0)
    temp[1:, 0, 0] = 600                                          # one pixel of 16: the cell mean is above 80 C
    arr, c, _ = f.reduce_plot(temp, [0, 5, 10, 15], PX, np.ones((8, 8), bool))
    assert c[2, 0, 0] > f.BURNED_C and not np.isfinite(arr).any()
    temp[1:, :2, :4] = 600                                        # half of the cell
    arr, _, _ = f.reduce_plot(temp, [0, 5, 10, 15], PX, np.ones((8, 8), bool))
    assert arr[0, 0] == 10 and np.isinf(arr[1, 1])                # dated by the second hot frame


def test_a_single_hot_frame_or_a_gap_confirms_nothing():
    temp = np.full((3, 4, 4), 25.0)
    temp[1] = 600
    assert np.isinf(f.reduce_plot(temp, [0, 5, 10], PX, np.ones((4, 4), bool))[0]).all()
    temp[2] = 600
    assert np.isinf(f.reduce_plot(temp, [0, 5, 300], PX, np.ones((4, 4), bool))[0]).all()


def test_arrival_follows_the_true_front():
    temp, t, valid, arr = plot()
    got, _, _ = f.reduce_plot(temp, t, PX, valid)
    true = np.median(arr.reshape(48, CELL_PX, 48, CELL_PX).transpose(0, 2, 1, 3).reshape(48, 48, -1), -1)
    both = np.isfinite(got) & np.isfinite(true)
    assert both.mean() > 0.4 and np.abs(got[both] - true[both]).max() <= 40


def test_battery_gap_and_documented_ignition_drop_issue_times():
    whole = f.on_grid(dt=60.0, **ready())
    gap = f.on_grid(dt=60.0, **ready(gap=(1200, 1500)))
    lit = f.on_grid(dt=60.0, **ready(), lit_s=[[1200, 1260]])
    n = [len(f.issue_times(b, 3)) for b in (whole, gap, lit)]
    assert (~gap.ok).sum() >= 4 and n[1] < n[0] and n[2] < n[0]


def test_interval_uses_the_truth_only_and_hits_the_target():
    p = ready(stop=False)
    dt, med = f.choose_interval([p])
    hot = {**p, "temp": p["temp"] + 500}
    assert f.choose_interval([hot]) == (dt, med)
    assert med[60.0] < med[120.0] < f.TARGET_ADVANCE              # 1 m/min on 1 m cells: about 2 cells in 120 s
    assert dt == 60 and f.choose_interval([p, p])[0] == 120       # one plot is too short at 120 s, two are not


def test_two_burns_give_a_verdict_and_one_does_not():
    r = f.burn_result("synthetic", [ready(seed=1, rate=1.2), ready(seed=2, rate=1.2)])
    c = r["comparisons"]
    assert r["adequate"] and r["holds"]["E76"] and set(r["variants"]) == set(f.VARIANTS)
    assert c["age over dist"]["median"] > 0 and c["abs over dist"]["median"] > 0
    assert f.verdict([r, r])["decided"] and not f.verdict([r, {**r, "adequate": False}])["decided"]


def test_a_plot_folder_with_a_missing_time_is_refused(tmp_path):
    temp, t, valid, _ = plot(minutes=5)
    np.save(tmp_path / "temp.npy", temp)
    np.save(tmp_path / "valid.npy", valid)
    for times, good in ((t, True), (t[:-1], False)):
        (tmp_path / "meta.json").write_text(json.dumps(dict(t=times.tolist(), px_m=PX, unit="c")))
        if good:
            assert f.load_plot(tmp_path)["cell"] == 1
        else:
            with pytest.raises(ValueError):
                f.load_plot(tmp_path)
