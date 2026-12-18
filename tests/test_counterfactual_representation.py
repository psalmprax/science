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


def test_near_duplicate_rejected():
    x = np.arange(20, dtype=float).reshape(10, 2)
    with pytest.raises(ValueError, match="near-duplicate"):
        compare_representations(x, np.ones(10), x + 1e-8, np.ones(10),
                                near_duplicate_atol=1e-7)


def test_group_leakage_rejected():
    x = np.arange(20, dtype=float).reshape(10, 2)
    with pytest.raises(ValueError, match="share groups"):
        compare_representations(x, np.ones(10), x + 100, np.ones(10),
                                train_groups=["a"]*10, validation_groups=["a"]*10)


def test_disjoint_groups_not_proof_of_independence():
    x = np.arange(20, dtype=float).reshape(10, 2)
    r = compare_representations(x, np.ones(10), x + 100, np.ones(10),
                                train_groups=["a"]*10, validation_groups=["b"]*10)
    assert r["group_disjoint_checked"] and not r["independence_verified"]


def test_temporal_embargo():
    x = np.arange(20, dtype=float).reshape(10, 2)
    with pytest.raises(ValueError, match="temporal separation"):
        compare_representations(x, np.ones(10), x+100, np.ones(10),
                                train_times=np.arange(10), validation_times=np.arange(10,20),
                                temporal_gap=2)
    r = compare_representations(x, np.ones(10), x+100, np.ones(10),
                                train_times=np.arange(10), validation_times=np.arange(12,22),
                                temporal_gap=2)
    assert r["temporal_disjoint_checked"] and not r["independence_verified"]


def test_large_finite_validation_residual():
    rng = np.random.default_rng(42)
    x, v = rng.normal(size=(20, 2)), rng.normal(size=(20, 2))
    report = compare_representations(x, np.zeros(20), v, np.full(20, 1e200))
    for arm in report["results"].values():
        assert arm["status"] == "MEASURED"
        assert arm["validation_rms"] == pytest.approx(1e200)


def test_group_iterator_consumption_is_bounded():
    x = np.arange(20, dtype=float).reshape(10, 2)
    consumed = []

    def groups():
        while True:
            consumed.append(1)
            assert len(consumed) <= 11
            yield "a"

    with pytest.raises(ValueError, match="group identifiers"):
        compare_representations(x, np.ones(10), x + 100, np.ones(10),
                                train_groups=groups(), validation_groups=["b"] * 10)
    assert len(consumed) == 11


@pytest.mark.parametrize("size", [0, 257, 100000])
def test_invalid_group_identifier_size(size):
    x = np.arange(20, dtype=float).reshape(10, 2)
    with pytest.raises(ValueError, match="group identifiers"):
        compare_representations(x, np.ones(10), x + 100, np.ones(10),
                                train_groups=["a" * size] * 10,
                                validation_groups=["b"] * 10)


def test_group_identifier_size_boundary():
    x = np.arange(20, dtype=float).reshape(10, 2)
    report = compare_representations(x, np.ones(10), x + 100, np.ones(10),
                                     train_groups=["a" * 256] * 10,
                                     validation_groups=["b" * 256] * 10)
    assert report["group_disjoint_checked"]
    assert report["independence_verified"] is False
