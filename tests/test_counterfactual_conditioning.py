import numpy as np
import pytest

from apedp_dyn.discovery_l2.counterfactual_conditioning import compare_conditioning


def test_scaling_recovers_numerical_rank():
    t = np.linspace(-1, 1, 100)
    x = np.column_stack([np.ones_like(t) * 1e18, t])
    y = 2 + 3 * t
    report = compare_conditioning(x, y)
    assert report["baseline"]["rank"] == 1
    assert report["alternative"]["rank"] == 2
    assert report["alternative"]["residual_rms"] < 1e-10
    assert report["baseline"]["residual_rms"] > 1
    assert report["promotion"] is None
    assert report["causal_claim"] is None


def test_scaling_does_not_invent_rank():
    x = np.ones((10, 2))
    report = compare_conditioning(x, np.arange(10))
    assert report["alternative"]["rank"] == 1


@pytest.mark.parametrize("x,y", [
    ([[float("nan")]], [1]),
    ([[1, 2]], [1]),
    ([[1]], [1, 2]),
    (np.ones((4097, 1)), np.ones(4097)),
])
def test_invalid_design(x, y):
    with pytest.raises(ValueError):
        compare_conditioning(x, y)


def test_large_finite_residual_rms():
    x = np.zeros((8, 1))
    y = np.full(8, 1e200)
    report = compare_conditioning(x, y)
    for arm in ("baseline", "alternative"):
        assert report[arm]["status"] == "MEASURED"
        assert report[arm]["residual_rms"] == pytest.approx(1e200)
