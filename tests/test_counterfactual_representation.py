import numpy as np
import pytest

from apedp_dyn.discovery_l2.counterfactual_representation import compare_representations


@pytest.mark.parametrize("kind", ["PRODUCT", "SUM_SQUARE", "ADDITIVE_SQUARE"])
def test_distinct_bases(kind):
    rng = np.random.default_rng(42)
    x, v = rng.normal(size=(100, 2)), rng.normal(size=(80, 2))
    def target(rows):
        a, b = rows.T
        return 2 + a - b + {"PRODUCT": a*b, "SUM_SQUARE": (a+b)**2,
                            "ADDITIVE_SQUARE": a*a+b*b}[kind]
    report = compare_representations(x, target(x), v, target(v))
    assert report["results"][kind]["validation_rms"] < 1e-10
    assert all(r["validation_rms"] > 0.1 for k, r in report["results"].items() if k != kind)
    assert report["selected"] is None and report["promotion"] is None


def test_constant_target_does_not_select_representation():
    x = np.random.default_rng(7).normal(size=(30, 2))
    report = compare_representations(x, np.ones(30), x + 1, np.ones(30))
    assert all(r["validation_rms"] < 1e-10 for r in report["results"].values())
    assert report["selected"] is None


def test_nonfinite_input_rejected():
    x = np.ones((4, 2))
    with pytest.raises(ValueError):
        compare_representations(x, np.ones(4), x * np.inf, np.ones(4))


def test_reordered_overlap_rejected():
    x = np.arange(20, dtype=float).reshape(10, 2)
    with pytest.raises(ValueError, match="share input coordinates"):
        compare_representations(x, np.ones(10), x[::-1], np.zeros(10))
