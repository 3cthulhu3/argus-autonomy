"""v2.6 part B: the arrival forecast learned from a fire's own maps."""

import numpy as np
import pytest

from argus_autonomy.arrival import BIN_M_MIN, N_BINS, FireMaps, _monotone, forecast, front_geometry, learn

CELL = 5.0


def growing_disc(speed_m_min, times, n=121):
    rr, cc = np.indices((n, n))
    d = np.hypot(rr - n // 2, cc - n // 2) * CELL
    return FireMaps.build([d <= 20 + speed_m_min * t for t in times], times, CELL)


def test_uniform_growth_is_forecast_exactly_up_to_the_grid():
    v = 5.0
    m = growing_disc(v, np.arange(0, 41, 4.0))
    p = forecast(m, 5, 12.0, "dist")
    truth = m.burned[8]
    assert ((p >= 0.5) != truth).sum() * CELL ** 2 < 2 * np.pi * 120 * 2 * CELL    # less than two cells of perimeter
    assert learn(m, 5, "dist").buffer_speed(0.5)[0] == pytest.approx(v, abs=1.0)


def test_no_look_ahead():
    m = growing_disc(4.0, np.arange(0, 41, 4.0))
    burned = m.burned.copy()
    burned[6:] = True                                     # rewrite the future
    m2 = FireMaps.build(burned, m.t_min, CELL)
    for method in ("dist", "age"):
        assert np.array_equal(forecast(m, 5, 12.0, method), forecast(m2, 5, 12.0, method))


def test_stalled_flank_gets_a_lower_probability_only_with_age():
    n = 100
    rr, cc = np.indices((n, n))
    maps = [(cc >= 40) & (cc <= 50 + 3 * k) & (rr > 10) & (rr < 90) for k in range(7)]       # only the right side moves
    m = FireMaps.build(maps, 4.0 * np.arange(7), CELL)
    d, a = forecast(m, 6, 4.0, "dist"), forecast(m, 6, 4.0, "age")
    head, rear = (50, 70), (50, 38)                                                          # both 2 cells from the fire
    assert d[head] == d[rear]
    assert a[head] > 2 * a[rear], (a[head], a[rear], d[head])


def test_buffer_speed_is_the_forecast():
    m = growing_disc(6.0, np.arange(0, 41, 4.0))
    k, hor, p = 6, 10.0, 0.3
    r = learn(m, k, "age").buffer_speed(p)
    d, age = front_geometry(m, k)
    inside = d < r[age] * hor
    out = ~m.burned[k]
    assert np.array_equal(inside[out], (forecast(m, k, hor, "age") >= p)[out])


def test_monotone_fit_matches_brute_force():
    k, n = np.array([3.0, 1, 4, 0, 0]), np.array([4.0, 4, 5, 0, 5])
    g = _monotone(k, n)
    assert (np.diff(g) <= 1e-12).all()
    assert g[0] == pytest.approx(0.75) and g[1] == g[2] == pytest.approx(5 / 9) and g[-1] == 0


def test_newly_lit_ground_does_not_teach():
    t = np.arange(0, 21, 4.0)
    m = growing_disc(3.0, t)
    burned = m.burned.copy()
    spot = np.zeros(m.valid.shape, bool)
    spot[5:15, 5:15] = True
    burned[3:] |= spot
    unknown = np.zeros_like(burned)
    unknown[3] = spot
    clean, masked = learn(m, 3, "dist").g, learn(FireMaps.build(burned, t, CELL, unknown=unknown), 3, "dist").g
    dirty = learn(FireMaps.build(burned, t, CELL), 3, "dist").g
    far = -1                                              # the fastest bin: only the spot can have burned there
    assert clean[0, far] == masked[0, far] == 0 and dirty[0, far] > 0


def test_rejects_invalid_input():
    b = np.zeros((2, 5, 5), bool)
    b[0, 2, 2] = True
    ok = np.ones((5, 5), bool)
    with pytest.raises(ValueError):
        FireMaps(b, np.array([0.0, 1.0]), CELL, ok, np.zeros_like(b))        # shrinking fire
    with pytest.raises(ValueError):
        FireMaps.build(b, [1.0, 1.0], CELL)
    m = FireMaps.build(b, [0.0, 4.0], CELL)
    with pytest.raises(ValueError):
        forecast(m, 0, 4.0, "age")                                           # one map teaches nothing
    with pytest.raises(ValueError):
        forecast(m, 1, 0.0, "age")
    assert N_BINS * BIN_M_MIN > 60
