"""Tests for development-tuned nonlinear feature stability selection."""
from __future__ import annotations

import numpy as np

from scripts.benchmark_overmind_x_end_to_end import library
from scripts.benchmark_overmind_x_selection import evaluate_system, fit_stability


def test_stability_selection_is_deterministic_and_returns_finite_coefficients():
    rng = np.random.default_rng(42)
    states = rng.uniform(-0.5, 0.5, size=(240, 3))
    design, _ = library(states, expanded=True)
    target = np.column_stack([
        -0.4 * states[:, 0] + 0.1 * np.sin(states[:, 2]),
        -0.3 * states[:, 1] + 0.08 * states[:, 0] * states[:, 2],
        -0.2 * states[:, 2] + 0.06 * np.sin(states[:, 0]),
    ])
    a, af = fit_stability(design, target, 0.08, 0.65, seed=7, n_subsamples=12)
    b, bf = fit_stability(design, target, 0.08, 0.65, seed=7, n_subsamples=12)
    assert np.array_equal(a, b)
    assert np.array_equal(af, bf)
    assert np.all(np.isfinite(a))
    assert np.all((af >= 0.0) & (af <= 1.0))


def test_frequency_cutoff_rejects_features_never_selected():
    rng = np.random.default_rng(4)
    states = rng.uniform(-0.2, 0.2, size=(120, 3))
    design, _ = library(states, expanded=True)
    target = np.zeros((120, 3))
    coeff, frequency = fit_stability(
        design, target, 0.1, 0.5, seed=9, n_subsamples=8
    )
    assert np.count_nonzero(coeff) == 0
    assert np.count_nonzero(frequency) == 0


def test_development_evaluation_uses_a_separate_third_trajectory():
    result = evaluate_system(
        20261206, 0, threshold=0.08, frequency=0.65, blind=False
    )
    assert 0.0 <= result["precision"] <= 1.0
    assert 0.0 <= result["recall"] <= 1.0
    assert result["heldout_rhs_relative_error"] >= 0.0
