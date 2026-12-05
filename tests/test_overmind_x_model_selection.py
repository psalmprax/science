"""Tests for development-tuned nonlinear model selection."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.benchmark_overmind_x_model_selection import (
    HELDOUT_SEED,
    THRESHOLDS,
    refit_support,
    run,
    stlsq,
    trajectory_blocks,
    tune_threshold,
    validation_objective,
)


def test_trajectory_blocks_require_exact_three_trajectory_shape():
    values = np.arange(1503 * 3, dtype=float).reshape(1503, 3)
    blocks = trajectory_blocks(values)
    assert len(blocks) == 3
    assert all(block.shape == (501, 3) for block in blocks)
    with pytest.raises(ValueError):
        trajectory_blocks(values[:-1])


def test_stlsq_recovers_simple_sparse_linear_system():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 3))
    design = np.column_stack([np.ones(500), x, x[:, 0] * x[:, 1]])
    truth = np.array([[0.0, 0.0], [-0.4, 0.0], [0.0, 0.3],
                      [0.0, 0.0], [0.0, 0.0]])
    target = design @ truth + rng.normal(0.0, 0.001, (500, 2))
    fitted = stlsq(design, target, threshold=0.05)
    assert abs(fitted[1, 0] + 0.4) < 0.01
    assert abs(fitted[2, 1] - 0.3) < 0.01
    assert np.count_nonzero(np.abs(fitted) > 1e-10) == 2


def test_refit_support_does_not_add_terms():
    rng = np.random.default_rng(7)
    design = rng.normal(size=(100, 4))
    target = design[:, [1]] * 2.0
    support = np.zeros((4, 1), dtype=bool)
    support[1, 0] = True
    fitted = refit_support(design, target, support)
    assert np.count_nonzero(np.abs(fitted) > 1e-10) == 1
    assert abs(fitted[1, 0] - 2.0) < 1e-10


def test_validation_objective_penalizes_unnecessary_terms():
    rng = np.random.default_rng(9)
    design = rng.normal(size=(300, 3))
    target = (2 * design[:, [0]]) + rng.normal(0, 0.01, (300, 1))
    sparse = np.zeros((3, 1))
    sparse[0, 0] = 2.0
    redundant = sparse.copy()
    redundant[1, 0] = 1e-8
    assert validation_objective(sparse, design, target) < validation_objective(
        redundant, design, target
    )


def test_tuning_uses_only_development_seed_and_known_grid():
    result = tune_threshold(seed=20261206, n_systems=8, expanded=True)
    assert result["development_seed"] == 20261206
    assert result["selected_threshold"] in THRESHOLDS
    assert set(map(float, result["all_threshold_objectives"])) == set(THRESHOLDS)


def test_heldout_run_reports_all_selection_arms():
    result = run(dev_systems=8, heldout_systems=8)
    methods = {item["method"] for item in result["methods"]}
    assert methods == {
        "polynomial_cv", "expanded_fixed_008", "expanded_cv", "expanded_stability"
    }
    assert result["heldout"]["seed"] == HELDOUT_SEED
    for item in result["methods"]:
        assert 0.0 <= item["precision"] <= 1.0
        assert 0.0 <= item["recall"] <= 1.0
        assert item["fit_calls"] > 0
        assert item["mean_heldout_rhs_relative_error"] >= 0.0
