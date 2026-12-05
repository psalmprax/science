"""Tests for APEDP route integration and fresh forward evaluation."""
from __future__ import annotations

import numpy as np

from scripts.benchmark_overmind_x_apedp_referee import (
    APEDP_HELDOUT_SEED,
    candidate_formula,
    combine_window_rows,
    evaluate_law,
    forward_audit,
)
from scripts.benchmark_overmind_x_model_selection_v3 import (
    DT,
    SAMPLES,
    library,
    simulate,
)


def test_apedp_heldout_seed_is_separate_from_v3_evaluation():
    assert APEDP_HELDOUT_SEED == 20270317
    assert APEDP_HELDOUT_SEED != 20261206
    assert APEDP_HELDOUT_SEED != 20270203


def test_candidate_formula_uses_apedp_state_names_and_interaction_terms():
    states = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.4]])
    _, names = library(states, expanded=True)
    coefficients = np.zeros((len(names), 3))
    coefficients[names.index("x"), 0] = -0.3
    coefficients[names.index("sin(z)"), 0] = 0.1
    formula = candidate_formula(coefficients, names, 0)
    assert "x0" in formula and "sin(x2)" in formula
    values = evaluate_law(formula, states)
    assert values.shape == (2,)

    interactions = np.zeros((len(names), 3))
    interactions[names.index("xy"), 0] = 0.2
    interactions[names.index("xz"), 0] = 0.3
    interactions[names.index("yz"), 0] = 0.4
    interaction_formula = candidate_formula(interactions, names, 0)
    assert "x0*x1" in interaction_formula
    assert "x0*x2" in interaction_formula
    assert "x1*x2" in interaction_formula
    expected = (
        0.2 * states[:, 0] * states[:, 1]
        + 0.3 * states[:, 0] * states[:, 2]
        + 0.4 * states[:, 1] * states[:, 2]
    )
    assert np.allclose(evaluate_law(interaction_formula, states), expected)


def test_window_rows_combine_multiple_independent_paths():
    states, _, _ = simulate(20261206, 0, noisy=True, n_trajectories=4)
    rows = combine_window_rows(states)
    assert rows.states.shape == (40, 3)
    assert rows.rates.shape == (40, 3)
    assert rows.rate_sd.shape == (3,)
    assert all(value >= 1 for value in rows.degree)


def test_forward_audit_abstains_if_any_component_is_missing():
    clean = np.zeros((2, SAMPLES, 3))
    result = forward_audit(["x1", None, "-x2"], clean)
    assert result["verdict"] == "ABSTAINED_INCOMPLETE_FIELD"


def test_forward_audit_rejects_an_incorrect_complete_field():
    t = np.linspace(0, DT * (SAMPLES - 1), SAMPLES)
    clean = np.zeros((1, SAMPLES, 3))
    clean[0, :, 0] = np.sin(t)
    clean[0, :, 1] = np.cos(t)
    clean[0, :, 2] = 0.25
    result = forward_audit(["0", "0", "0"], clean)
    assert result["verdict"] == "FORWARD_REJECT"
    assert result["mean_r2"] < 0.95
