"""v2.6: displaced looks and the test that integrates the displacement out."""

import itertools

import numpy as np
import pytest

from argus_autonomy import NOMINAL
from argus_autonomy.config import EMPTY, FIRE, HOT, K_CLASSES, RECOMMENDED, WARM, DecoyConfig
from argus_autonomy.decision import run_decision_mission
from argus_autonomy.georef import (
    GeorefError,
    OffsetFilter,
    OffsetModel,
    OffsetProcess,
    _Lattice,
    bilinear,
    displaced_rates,
)
from argus_autonomy.perception import CategoricalFilter, class_theta

THETA = class_theta(NOMINAL.sensor, DecoyConfig())
RATES = np.stack([1 - THETA, THETA], axis=1)
NO_ERR = GeorefError(0.0, 0.0, 60.0, "area")


def model(sigma_m, **kw):
    return OffsetModel(**({"sigma_m": sigma_m, "drift_share": 0.5, "tau_s": 60.0, "track": False} | kw))


def random_prior(n, rng):
    p = rng.dirichlet([20, 1, 1, 1], size=(n, n))
    return np.moveaxis(p, -1, 0)


def test_bilinear_weights_are_overlap_areas():
    base, w = bilinear(np.array([[0.25, -0.5], [0.0, 0.0], [-1.0, 2.0]]))
    assert np.allclose(w.sum(-1), 1) and (w >= 0).all()
    assert tuple(base[0]) == (0, -1) and np.allclose(w[0], [0.75 * 0.5, 0.75 * 0.5, 0.25 * 0.5, 0.25 * 0.5])
    assert np.allclose(w[2], [1, 0, 0, 0])


def test_displaced_rates_integer_shift_and_max():
    cls = np.zeros((9, 9), np.int8)
    cls[4, 4] = HOT
    fp = (slice(2, 7), slice(2, 7))
    p = displaced_rates(cls, fp, np.array([1.0, 0.0]), RATES, "area")[..., 1]
    assert p[1, 2] == pytest.approx(THETA[HOT])            # reported one row above where it was measured
    assert p.sum() == pytest.approx(THETA[HOT] + 24 * THETA[EMPTY])
    half = displaced_rates(cls, fp, np.array([0.5, 0.0]), RATES, "area")[..., 1]
    assert half[1, 2] == pytest.approx(half[2, 2]) == pytest.approx(0.5 * (THETA[HOT] + THETA[EMPTY]))
    mx = displaced_rates(cls, fp, np.array([0.1, 0.0]), RATES, "max")[..., 1]
    assert mx[1, 2] == mx[2, 2] == THETA[HOT]


def test_offset_process_is_stationary_and_correlated():
    err = GeorefError(5.0, 10.0, 60.0, "area")
    e = np.array([[(p := OffsetProcess(err, 25.0, 10.0, s)).step(), p.step(), p.step()] for s in range(4000)]) * 25
    assert e.std(axis=(0, 2)) == pytest.approx(np.sqrt(125) * np.ones(3), rel=0.04)
    lag2 = (e[:, 0] * e[:, 2]).mean()
    assert lag2 == pytest.approx(100 * np.exp(-20 / 60), rel=0.08)


@pytest.mark.parametrize("fam,seed", [("B", 5000), ("A", 5001), ("C", 5002), ("B", 5003)])
def test_zero_error_reproduces_v1(fam, seed):
    ref = run_decision_mission(NOMINAL, "M3", fam, seed, sprt=RECOMMENDED["NOMINAL"])
    world = run_decision_mission(NOMINAL, "M3", fam, seed, sprt=RECOMMENDED["NOMINAL"], georef=NO_ERR)
    both = run_decision_mission(NOMINAL, "M3", fam, seed, sprt=RECOMMENDED["NOMINAL"], georef=NO_ERR,
                                offset_model=model(0.0))
    assert world.llr == ref.llr
    assert both.decision == ref.decision and both.t_decision_min == pytest.approx(ref.t_decision_min, nan_ok=True)
    assert np.allclose(both.llr, ref.llr, atol=1e-6)


def _enumerate(prior, y_rc, y, weights_q, base, w):
    """Exact posterior marginals and evidence for ONE reading, by enumerating offset, source cell, class."""
    n = prior.shape[1]
    post = np.zeros_like(prior)
    ev = 0.0
    for q, pq in enumerate(weights_q):
        cells = [(y_rc[0] + base[q][0] + a, y_rc[1] + base[q][1] + b) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))]
        for combo in itertools.product(range(K_CLASSES), repeat=4):
            pr = np.prod([prior[k][cells[i]] for i, k in enumerate(combo)])
            hit = sum(w[q][i] * THETA[k] for i, k in enumerate(combo))
            j = pq * pr * (hit if y else 1 - hit)
            ev += j
            joint = prior * j                              # cells not looked at keep their prior
            for i, k in enumerate(combo):
                joint[:, cells[i][0], cells[i][1]] = 0
                joint[k, cells[i][0], cells[i][1]] = j
            post += joint
    assert n == prior.shape[2]
    return post / ev, np.log(ev)


@pytest.mark.parametrize("y", [0, 1])
def test_single_reading_is_exact(y):
    rng = np.random.default_rng(3)
    prior = random_prior(7, rng)
    lat = _Lattice(model(10.0), 25.0, 10.0)
    f = OffsetFilter(CategoricalFilter(prior, THETA, None), lat)
    ll = f.assimilate((slice(3, 4), slice(3, 4)), np.array([[y]]), RATES)
    post, ev = _enumerate(prior, (3, 3), y, np.exp(lat.stationary), lat.base, lat.w)
    assert ll == pytest.approx(ev, abs=1e-9)
    assert np.allclose(f.probs, post, atol=2e-6)


def test_footprint_evidence_sums_to_one():
    """(1) is a probability distribution over readings, whatever the offset belief."""
    prior = random_prior(8, np.random.default_rng(4))
    lat = _Lattice(model(10.0, track=True), 25.0, 10.0)
    tot = 0.0
    for bits in itertools.product((0, 1), repeat=4):
        f = OffsetFilter(CategoricalFilter(prior, THETA, None), lat)
        tot += np.exp(f.assimilate((slice(3, 5), slice(3, 5)), np.array(bits).reshape(2, 2), RATES))
    assert tot == pytest.approx(1.0, abs=1e-9)


def test_offset_posterior_finds_a_known_displacement():
    """A mapped hot source seen displaced: the offset, not the map, takes the blame."""
    n = 21
    prior = np.zeros((K_CLASSES, n, n))
    prior[HOT] = 1e-4
    prior[HOT, 9:11, 9:11] = 0.999
    prior[EMPTY] = 1 - prior[HOT]
    z = np.zeros((7, 7), int)
    z[2:4, 1:3] = 1                                        # reported at rows 9-10, cols 8-9: truth is at +1 col
    lat = _Lattice(model(15.0, track=True, drift_share=0.8), 25.0, 10.0)
    f = OffsetFilter(CategoricalFilter(prior, THETA, None), lat)
    f.assimilate((slice(7, 14), slice(7, 14)), z, RATES)
    mean_e = (f.drift.sum(axis=0) * np.unique(lat.q[:, 1])).sum()
    assert mean_e > 0.3
    assert f.probs[HOT, 9, 8] < 0.05 and f.probs[HOT, 9, 9] > 0.99
    naive = CategoricalFilter(prior, THETA, None)
    naive.update((slice(7, 14), slice(7, 14)), z.astype(bool))
    assert f.probs[HOT, 9, 8] < naive.probs[HOT, 9, 8]


def test_drift_belief_stays_normalised_and_forgets():
    lat = _Lattice(model(10.0, track=True), 25.0, 10.0)
    f = OffsetFilter(CategoricalFilter(random_prior(9, np.random.default_rng(1)), THETA, None), lat)
    f.assimilate((slice(2, 6), slice(2, 6)), np.eye(4, dtype=int), RATES)
    for _ in range(200):
        f.tick()
    assert f.drift.sum() == pytest.approx(1.0)
    ax = np.unique(lat.q[:, 0])
    assert (f.drift.sum(1) * ax).sum() == pytest.approx(0.0, abs=1e-3)


def test_lattice_refinement_changes_little():
    """Halving the lattice step moves the evidence of a footprint by much less than one threshold unit."""
    rng = np.random.default_rng(7)
    prior = random_prior(15, rng)
    z = (rng.random((7, 7)) < 0.2).astype(int)
    ev = [OffsetFilter(CategoricalFilter(prior, THETA, None), _Lattice(model(10.0, step=s, n_sigma=3.0), 25.0, 10.0))
          .assimilate((slice(4, 11), slice(4, 11)), z, RATES) for s in (0.4, 0.2, 0.1)]
    assert abs(ev[0] - ev[2]) < 0.1 and abs(ev[1] - ev[2]) <= abs(ev[0] - ev[2]) + 1e-3


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        GeorefError(-1, 0, 60, "area")
    with pytest.raises(ValueError):
        run_decision_mission(NOMINAL, "M0", "B", 5000, offset_model=model(5.0))
    assert {EMPTY, FIRE, WARM, HOT} == set(range(K_CLASSES))


def test_close_look_evidence_sums_to_one():
    prior = random_prior(8, np.random.default_rng(5))
    lik = np.asarray(DecoyConfig().close_lik)
    lat = _Lattice(model(10.0, track=True), 25.0, 10.0)
    tot = sum(np.exp(OffsetFilter(CategoricalFilter(prior, THETA, None), lat)
                     .assimilate((slice(3, 4), slice(3, 6)), np.array(y).reshape(1, 3), lik))
              for y in itertools.product((0, 1, 2), repeat=3))
    assert tot == pytest.approx(1.0, abs=1e-9)
