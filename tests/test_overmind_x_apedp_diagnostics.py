"""Tests for post-hoc APEDP route diagnostics."""
from __future__ import annotations

import numpy as np

from scripts.benchmark_overmind_x_model_selection_v3 import (
    SYSTEM_TERM_NAMES,
    rhs,
)
from scripts.diagnose_overmind_x_apedp_referee import (
    relative_rhs_error,
    state_domain_summary,
)


def test_relative_rhs_error_is_zero_for_the_known_true_component():
    coefficients = np.zeros((3, len(SYSTEM_TERM_NAMES)))
    coefficients[0, 0] = -0.4
    states = np.array([[0.1, 0.2, 0.3], [0.4, -0.1, 0.8]])
    assert relative_rhs_error("-0.4*x0", states, coefficients, 0) < 1e-12
    assert np.allclose(rhs(states, coefficients)[:, 0], -0.4 * states[:, 0])


def test_state_domain_summary_reports_coordinatewise_ranges():
    states = np.array([[0.0, 2.0, -1.0], [1.0, 3.0, 4.0]])
    summary = state_domain_summary(states)
    assert summary["minimum"] == [0.0, 2.0, -1.0]
    assert summary["maximum"] == [1.0, 3.0, 4.0]
    assert len(summary["standard_deviation"]) == 3


def _constant_basis(values: np.ndarray) -> np.ndarray:
    return np.ones((len(values), 1))


def test_precision_adjustment_respects_confirmation_rate_sd_without_refitting():
    from apedp_dyn.discovery_l2 import contrast_confirmation as cc
    from scripts.diagnose_overmind_x_apedp_referee import precision_adjusted_candidates

    dev_basis = np.ones((4, 1))
    coefficients = np.array([1.0])
    dev_y = np.array([0.9, 1.1, 0.9, 1.1])
    candidate = cc.FittedCandidate(
        "constant", _constant_basis, coefficients, dev_basis, dev_y
    )
    original_scale = cc.noise_scale(candidate, "absolute")
    adjusted, details = precision_adjusted_candidates([candidate], 0.5)
    assert len(adjusted) == 1
    assert np.isclose(cc.noise_scale(adjusted[0], "absolute"), 0.5)
    assert np.isclose(cc.noise_scale(candidate, "absolute"), original_scale)
    assert adjusted[0].coef is candidate.coef
    assert adjusted[0].dev_basis is candidate.dev_basis
    assert details["candidate_residuals_inflated"] == [True]


def test_precision_adjustment_never_reduces_the_original_noise_scale():
    from apedp_dyn.discovery_l2 import contrast_confirmation as cc
    from scripts.diagnose_overmind_x_apedp_referee import precision_adjusted_candidates

    candidate = cc.FittedCandidate(
        "constant", _constant_basis, np.array([1.0]), np.ones((4, 1)),
        np.array([0.5, 1.5, 0.5, 1.5]),
    )
    original_scale = cc.noise_scale(candidate, "absolute")
    adjusted, details = precision_adjusted_candidates([candidate], original_scale / 2)
    assert adjusted[0] is candidate
    assert np.isclose(cc.noise_scale(adjusted[0], "absolute"), original_scale)
    assert details["candidate_residuals_inflated"] == [False]
