"""The edge test of a reported law (apedp_dyn/discovery_l2/edge_rows.py): development only, not in force."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.conf.discovery_checks import LAST_CHECKS_TEST_LEVEL
from apedp_dyn.discovery_l2 import edge_rows

SHARE = 0.15


def _table(f, d: int, noise: float, seed: int, low: float = 1.0, high: float = 5.0, rows: int = 700):
    rng = np.random.default_rng(seed)
    X = rng.uniform(low, high, (rows, d))
    clean = f(X)
    return X, clean + noise * float(np.sqrt(np.mean(clean ** 2))) * rng.standard_normal(rows)


def _cubic(X: np.ndarray, y: np.ndarray) -> str:
    return " + ".join(f"{v:.15g}*x0**{3 - k}" for k, v in enumerate(np.polyfit(X[:, 0], y, 3)))


def test_each_fold_holds_out_one_input_s_edges_and_keeps_the_rest() -> None:
    X, y = _table(lambda x: x[:, 0] * x[:, 1] / x[:, 2], 3, 0.01, 0)
    out = edge_rows.edge_test("1.0*x0*x1/x2", ["x0", "x1", "x2"], X, y, share=SHARE, level=LAST_CHECKS_TEST_LEVEL)
    assert [fold["axis"] for fold in out["folds"]] == [0, 1, 2]
    for fold in out["folds"]:
        assert fold["edge_rows"] == pytest.approx(2 * SHARE * 700, abs=3)            # 15 % at each end of one input
        assert fold["inside_rows"] == pytest.approx(0.7 * 700, abs=3)                # 70 % kept, whatever the inputs
        assert fold["constants"] == 1
    assert out["applied"] and out["passed"] and out["per_input_level"] == pytest.approx(LAST_CHECKS_TEST_LEVEL / 3)


def test_a_true_law_passes_on_noisy_rows_a_steep_one_included() -> None:
    refused = 0
    for seed in range(40):
        X, y = _table(lambda x: 1.0 / np.sqrt(1.0 - x[:, 0] ** 2), 1, 0.01, seed, 0.0, 0.9)        # time dilation, to v = 0.9
        refused += not edge_rows.edge_test("1.0/sqrt(1.0 - 1.0*x0**2)", ["x0"], X, y, share=SHARE,
                                           level=LAST_CHECKS_TEST_LEVEL)["passed"]
    assert refused <= 3                                                                  # about the level: 1 in 100


def test_an_approximation_fitted_on_the_whole_table_fails_at_its_edges() -> None:
    caught = 0
    for seed in range(20):
        X, y = _table(lambda x: 1.0 / np.sqrt(1.0 - x[:, 0] ** 2), 1, 0.01, seed, 0.0, 0.9)
        caught += not edge_rows.edge_test(_cubic(X, y), ["x0"], X, y, share=SHARE, level=LAST_CHECKS_TEST_LEVEL)["passed"]
    assert caught == 20


def test_an_approximation_within_the_noise_at_the_edges_is_not_caught() -> None:
    """A cubic for 3 exp(-x/2) on [1, 5] stays within 1 % noise at the edges: the test cannot see it, and says nothing."""
    X, y = _table(lambda x: 3.0 * np.exp(-0.5 * x[:, 0]), 1, 0.01, 3)
    out = edge_rows.edge_test(_cubic(X, y), ["x0"], X, y, share=SHARE, level=LAST_CHECKS_TEST_LEVEL)
    assert out["applied"] and out["folds"][0]["constants"] == 4 and out["folds"][0]["p"] > 0.0


def test_a_law_that_is_not_a_number_on_the_edge_rows_fails() -> None:
    X, y = _table(lambda x: np.log(x[:, 0]), 1, 0.01, 0)
    out = edge_rows.edge_test("log(x0 - 6/5)", ["x0"], X, y, share=SHARE, level=LAST_CHECKS_TEST_LEVEL)   # exact: not refitted
    assert not out["passed"] and out["failed_on"] == [0]
    assert out["folds"][0]["why"] == "not a finite number on the edge rows"


def test_a_constant_the_refit_can_move_is_moved() -> None:
    X, y = _table(lambda x: np.log(x[:, 0]), 1, 0.01, 0)
    assert edge_rows.edge_test("log(x0 - 1.2)", ["x0"], X, y, share=SHARE, level=LAST_CHECKS_TEST_LEVEL)["applied"]


def test_relative_noise_and_a_law_without_constants() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(1.0, 5.0, (700, 2))
    clean = X[:, 0] ** 2 * X[:, 1]
    y = clean * (1 + 0.02 * rng.standard_normal(700))
    assert edge_rows.edge_test("x0**2*x1", ["x0", "x1"], X, y, share=SHARE, level=LAST_CHECKS_TEST_LEVEL, noise="relative")["passed"]
    out = edge_rows.edge_test("x0**2*x1", ["x0", "x1"], X, y, share=SHARE, level=LAST_CHECKS_TEST_LEVEL)
    assert all(fold["constants"] == 0 and fold["p"] is not None for fold in out["folds"])


def test_too_few_rows_is_said_and_not_counted_as_a_failure() -> None:
    X, y = _table(lambda x: 2.0 * x[:, 0] + 1.0, 1, 0.01, 0, rows=4)
    out = edge_rows.edge_test("2.0*x0 + 1.0", ["x0"], X, y, share=SHARE, level=LAST_CHECKS_TEST_LEVEL)
    assert out["passed"] and not out["applied"] and out["folds"][0]["why"] == "too few rows"
