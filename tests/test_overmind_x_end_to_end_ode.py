"""Tests for the end-to-end synthetic ODE discovery harness."""
from __future__ import annotations

import numpy as np

from scripts.benchmark_overmind_x_end_to_end import (
    library,
    rhs,
    run,
    system_coefficients,
    trajectories,
)


def test_generator_is_deterministic_and_three_dimensional():
    a = system_coefficients(20261206, 3)
    b = system_coefficients(20261206, 3)
    assert np.array_equal(a[0], b[0])
    states, rates, clean = trajectories(20261206, 3, noisy=True)
    assert states.shape == rates.shape == clean.shape == (1503, 3)
    assert np.all(np.isfinite(states))
    held_states, _, _ = trajectories(20261206, 3, noisy=False, initial_seed_offset=900001)
    assert np.array_equal(a[0], system_coefficients(20261206, 3)[0])
    assert not np.array_equal(states, held_states)


def test_feature_libraries_have_expected_size_and_finite_values():
    states = np.array([[0.2, -0.3, 0.4], [0.1, 0.2, -0.1]])
    polynomial, pnames = library(states, False)
    expanded, enames = library(states, True)
    assert polynomial.shape == (2, 10)
    assert expanded.shape == (2, 19)
    assert len(pnames) == 10 and len(enames) == 19
    assert np.all(np.isfinite(expanded))


def test_rhs_returns_three_rates():
    coefficients, _ = system_coefficients(9, 0)
    result = rhs(np.array([[0.1, 0.2, 0.3]]), coefficients)
    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))


def test_small_end_to_end_run_returns_both_matched_methods():
    result = run(seed=20261206, n_systems=8)
    assert result["systems"] == 8
    assert set(result["results"]) == {"polynomial", "expanded"}
    for metrics in result["results"].values():
        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert metrics["mean_heldout_rhs_relative_error"] >= 0.0
