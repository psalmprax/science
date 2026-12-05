"""Tests for QED-003 conditional-residual MMLM V3."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.benchmark_qed_003_conditional import (
    ARMS,
    OBJECTIVE_BUDGET,
    build_task,
)


def test_qed_003_has_six_new_families_and_representable_terms():
    from scripts.benchmark_qed_003_conditional import FAMILIES

    assert len(ARMS) == 6
    assert len(FAMILIES) == 6
    library_names = set(build_task("harmonic", 0).library.names)
    for variants in FAMILIES.values():
        assert len(variants) == 3
        for equation in variants:
            assert {name for name, _ in equation} <= library_names


def test_qed_003_task_data_are_deterministic_and_use_new_seed_family():
    first = build_task("duffing", 1, data_seed=20331306, budget=64)
    second = build_task("duffing", 1, data_seed=20331306, budget=64)
    np.testing.assert_array_equal(first.dev_states, second.dev_states)
    np.testing.assert_array_equal(first.dev_target, second.dev_target)
    np.testing.assert_array_equal(first.holdout_states, second.holdout_states)
    assert first.truth_names == ("x", "v", "x^3")
    assert first.seed != 20261205
    assert first.dev_states.shape == (960, 2)
    assert first.holdout_states.shape == (240, 2)
    objective = first.objective()
    assert objective.design.shape[0] == 960
    assert not hasattr(objective, "holdout_states")
    assert not hasattr(objective, "truth_support")
    assert not hasattr(objective, "truth_coefficients")


def test_qed_003_holdout_initial_condition_is_not_a_development_initial_condition():
    task = build_task("pendulum", 0)
    assert not np.allclose(task.dev_states[0], task.holdout_states[0])
    assert np.all(np.isfinite(task.dev_states))
    assert np.all(np.isfinite(task.dev_target))
    assert np.all(np.isfinite(task.holdout_states))


@pytest.mark.slow
def test_mmlm_v3_respects_shared_fit_budget_and_reports_screen_usage():
    from apedp_mmlm.quantum_discovery import MMLMQEDProposerV3

    task = build_task("harmonic", 0, budget=OBJECTIVE_BUDGET)
    result = MMLMQEDProposerV3().run_task(task, seed=313)
    assert result.evaluations <= OBJECTIVE_BUDGET
    assert result.budget == OBJECTIVE_BUDGET
    assert result.status in {"searched", "abstained"}
    if result.status == "searched":
        assert result.best is not None
        assert np.isfinite(result.best.objective)
        assert result.detail["conditional_residual_screen"]["enabled"] is True
        assert result.detail["conditional_residual_screen"]["objective_fit_calls"] == 0
        assert result.detail["conditional_screen_candidates_scored"] <= 12
