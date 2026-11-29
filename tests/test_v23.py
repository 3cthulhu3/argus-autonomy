"""v2.3 tests: the selector's algebra, the planned observation, and that v2.1 is untouched."""

import gzip
import json
from pathlib import Path

import numpy as np

from argus_autonomy import assimilation as a
from argus_autonomy import targeting as tg
from argus_autonomy.levelset import front_points

ROOT = Path(__file__).resolve().parents[1]
FROZEN = a.ExperimentConfig().with_filter(rw_wind_ms=0.8)


def test_variance_reduction_matches_explicit_kalman_formula():
    rng = np.random.default_rng(0)
    k, nz, ny = 12, 30, 5
    z = rng.normal(size=(nz, k))
    y = rng.normal(size=(ny, k))
    z -= z.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    z, y = z / np.sqrt(k - 1), y / np.sqrt(k - 1)
    r = rng.uniform(0.5, 2.0, ny)
    czy, cyy = z @ y.T, y @ y.T
    explicit = np.trace(czy @ np.linalg.solve(cyy + np.diag(r), czy.T))
    assert np.isclose(tg.variance_reduction(z, y, r), explicit, rtol=1e-10)


def test_variance_reduction_is_zero_for_uninformative_and_grows_with_precision():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(20, 10)) / 3
    y = rng.normal(size=(3, 10)) / 3
    assert tg.variance_reduction(z, np.zeros_like(y), np.ones(3)) == 0.0
    assert tg.variance_reduction(z, y, np.full(3, 0.1)) > tg.variance_reduction(z, y, np.full(3, 10.0))


def test_observe_at_snaps_to_the_true_front():
    w = a.make_world(FROZEN.world, 3, 30.0)
    pts = front_points(w.truth[20.0], FROZEN.world.front)
    obs = a.observe_at(w, 20.0, pts[5] + np.array([40.0, -30.0]), FROZEN.drone, np.random.default_rng(0))
    d = np.hypot(pts[:, 0] - obs.drone[0], pts[:, 1] - obs.drone[1])
    assert d.min() == 0.0 and len(obs.pts) > 0 and obs.wind is not None


def test_candidates_lie_on_the_planned_front_at_their_bearings():
    w = a.make_world(FROZEN.world, 4, 30.0)
    init = a.observe(w, 10.0, 0, FROZEN.drone, np.random.default_rng((4, 1)), full=True)
    ens = a.prior_ensemble(w, init, FROZEN.filt, np.random.default_rng((4, 2)))
    pts, centre = tg.plan_geometry(ens, FROZEN.world.front)
    bear, cand = tg.candidates(pts, centre, 8)
    assert cand.shape == (8, 2)
    ang = np.arctan2(cand[:, 1] - centre[1], cand[:, 0] - centre[0])
    assert np.all(np.abs(np.angle(np.exp(1j * (ang - bear)))) < np.radians(25))
    assert tg.choose_fixed(bear, 0) == 0                     # 37 deg is the first candidate


def test_legacy_path_reproduces_the_published_v21_record():
    """The observe() refactor must leave v2.1's held-out records unchanged (seed 21000, JE)."""
    with gzip.open(ROOT / "results" / "v21_heldout_runs.jsonl.gz", "rt") as fh:
        ref = next(r for r in map(json.loads, fh) if r["seed"] == 21000)
    rec = a.run_scenario(FROZEN, 21000, methods=("JE",))
    keys = [k_ for k_ in rec if k_.startswith("JE@")]
    assert keys
    for k_ in keys:
        if isinstance(rec[k_], float):
            assert np.isclose(rec[k_], ref[k_], rtol=1e-9, atol=1e-9), k_
        else:
            assert rec[k_] == ref[k_], k_


def test_tie_rule_falls_back_to_the_fixed_look():
    assert tg.pick(np.array([321.0, 322.0, 321.5]), 2) == (2, True)
    assert tg.pick(np.array([100.0, 150.0, 120.0]), 2) == (1, False)
    assert tg.pick(np.zeros(4), 3) == (3, True)


def test_worst_look_cover_is_one_for_a_small_fire_and_below_one_for_a_large_one():
    fc = FROZEN.world.front
    x, y = np.meshgrid(np.arange(fc.n) * fc.cell_m, -np.arange(fc.n) * fc.cell_m)
    c = fc.n * fc.cell_m / 2
    small = np.hypot(x - c, y + c) - 80.0
    large = np.hypot(x - c, y + c) - 900.0
    assert tg.worst_look_cover(small, fc, 300.0) == 1.0
    assert tg.worst_look_cover(large, fc, 300.0) < 0.95


def test_plan_geometry_ignores_extinguished_members_and_is_unchanged_otherwise():
    w = a.make_world(FROZEN.world, 4, 30.0)
    init = a.observe(w, 10.0, 0, FROZEN.drone, np.random.default_rng((4, 1)), full=True)
    ens = a.prior_ensemble(w, init, FROZEN.filt, np.random.default_rng((4, 2)))
    fc = FROZEN.world.front
    pts0, c0 = tg.plan_geometry(ens, fc)
    psibar = ens.psi.mean(axis=0)
    assert np.array_equal(pts0, front_points(psibar, fc))        # all burning: the plain mean
    dead = ens.copy()
    dead.psi[0] = 1e6                                             # one member's fire has gone out
    assert not (dead.psi.mean(axis=0) < 0).any()                  # the plain mean would be empty
    pts1, c1 = tg.plan_geometry(dead, fc)
    assert np.array_equal(pts1, front_points(ens.psi[1:].mean(axis=0), fc))
    dead.psi[:] = 1e6
    try:
        tg.plan_geometry(dead, fc)
        raise AssertionError("expected NoPlannedFire")
    except tg.NoPlannedFire:
        pass
