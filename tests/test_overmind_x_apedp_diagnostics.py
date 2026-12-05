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
