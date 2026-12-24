"""v2.5 estimator: it must not see the future, and it must use the front's state when there is one."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import v25_active_front as v  # noqa: E402

N, K = 60, 14


def fire():
    """A straight front along the middle row: the left half advances 2 cells per pass, the right half is dead."""
    arr = np.full((N, N), np.inf)
    arr[50:, :] = 0
    for k in range(1, K):
        arr[50 - 2 * k:52 - 2 * k, :N // 2] = k
    ratio = np.ones((K, N, N))
    for k in range(K):
        ratio[k][arr == k] = 8.0
        ratio[k][arr < k] = 1.5
    ratio[0][arr == 0] = 1.5
    return SimpleNamespace(name="synthetic", arr=arr, tod=np.arange(K) * 240.0, k0=0, mask=np.ones((N, N), bool),
                           root=np.where(np.isfinite(arr), 0, -1), burned=lambda k: arr <= k), ratio


@pytest.mark.parametrize("arm", list(v.N_CLASSES))
def test_forecast_ignores_the_future(arm):
    b, ratio = fire()
    k = 6
    p = {lead: q for _, lead, q in v.probability(b, ratio, arm, [k], (1, 3))}
    arr2, ratio2 = b.arr.copy(), ratio.copy()
    arr2[arr2 > k] = np.inf                      # the fire stops after the issue pass
    ratio2[k + 1:] = 99.0
    root2 = np.where(arr2 <= k, b.root, -1)
    root2[46:50, 30:50] = k + 2                  # a line lit later beside the dead front must not shape what is learned now
    b2 = SimpleNamespace(**{**vars(b), "arr": arr2, "root": root2, "burned": lambda j: arr2 <= j})
    p2 = {lead: q for _, lead, q in v.probability(b2, ratio2, arm, [k], (1, 3))}
    for lead in p:
        np.testing.assert_array_equal(p[lead], p2[lead])


def test_probability_is_a_probability_and_falls_with_distance():
    b, ratio = fire()
    (_, _, p), = v.probability(b, ratio, "dist", [6], (3,))
    assert p.min() >= 0 and p.max() <= 1
    col = p[:38, 10]                              # unburned column ahead of the active front, far to near
    assert (np.diff(col) >= -1e-12).all()


def test_active_front_beats_distance_and_shuffling_removes_it():
    b, ratio = fire()
    med = {a: np.median([r[4] for r in v.run(b, ratio, a, (3,))]) for a in ("dist", "abs", "age", "abs_shuf")}
    assert med["abs"] < 0.8 * med["dist"]
    assert med["age"] < 0.8 * med["dist"]
    assert med["abs_shuf"] > med["abs"]
