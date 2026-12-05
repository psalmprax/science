"""Tests for the persistently excited, RMS-scaled model-selection benchmark."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.benchmark_overmind_x_model_selection_v3 import (
    DEV_SEED,
    HELDOUT_SEED,
    THRESHOLDS,
    library,
    refit_support,
    run,
    simulate,
    stlsq,
    trajectory_blocks,
    tune_threshold,
)


def test_development_and_heldout_seed_families_are_disjoint():
    assert DEV_SEED != HELDOUT_SEED
    states, rates, clean = simulate(
        DEV_SEED, 2, noisy=True, n_trajectories=8
    )
    assert states.shape == rates.shape == clean.shape == (8, 201, 3)
    held, _, held_clean = simulate(
        DEV_SEED, 2, noisy=False, n_trajectories=8, initial_seed_offset=900001
    )
    assert np.array_equal(clean.shape, held_clean.shape)
    assert not np.array_equal(states, held)


def test_feature_library_has_19_finite_features():
    states = np.array([[0.2, -0.3, 0.4], [1.1, -1.2, 0.7]])
    design, names = library(states, True)
    assert design.shape == (2, 19)
    assert len(names) == 19
    assert np.all(np.isfinite(design))


def test_rms_scaled_stlsq_recovers_sparse_linear_equations():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 3))
    design = np.column_stack([np.ones(500), x, x[:, 0] * x[:, 1]])
    truth = np.array([[0.0, 0.0], [-0.4, 0.0], [0.0, 0.3],
                      [0.0, 0.0], [0.0, 0.0]])
    target = design @ truth + rng.normal(0.0, 0.001, (500, 2))
    fitted = stlsq(design, target, threshold=0.02)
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


def test_threshold_tuning_uses_only_development_family():
    result = tune_threshold(DEV_SEED, n_systems=8, expanded=True)
    assert result["development_seed"] == DEV_SEED
    assert result["selected_threshold"] in THRESHOLDS
    assert set(map(float, result["all_threshold_objectives"])) == set(THRESHOLDS)


def test_full_heldout_run_reports_all_selection_arms():
    result = run(dev_systems=8, heldout_systems=8)
    methods = {item["method"] for item in result["methods"]}
    assert methods == {
        "polynomial_cv", "expanded_fixed_002", "expanded_cv", "expanded_stability"
    }
    assert result["heldout"]["seed"] == HELDOUT_SEED
    for item in result["methods"]:
        assert 0.0 <= item["precision"] <= 1.0
        assert 0.0 <= item["recall"] <= 1.0
        assert item["fit_calls"] > 0
        assert item["mean_heldout_rhs_relative_error"] >= 0.0
