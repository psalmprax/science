"""Tests for the frozen QED-002 MMLM multisystem experiment."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_mmlm.quantum_discovery import MMLMQEDProposer
from scripts.benchmark_qed_002_mmlm import FAMILIES, OBJECTIVE_BUDGET, build_task


def test_all_six_families_are_represented_by_the_fixed_library():
    library_names = set(build_task("harmonic", 0).library.names)
    assert set(FAMILIES) == {
        "harmonic",
        "duffing",
        "pendulum",
        "cubic_drag",
        "cross_damping",
        "biased_oscillator",
    }
    for family, variants in FAMILIES.items():
        assert len(variants) == 3
        for named_coefficients in variants:
            assert {name for name, _ in named_coefficients} <= library_names


def test_task_generation_is_deterministic_and_development_only_objective_hides_truth():
    first = build_task("duffing", 1, data_seed=20261288, budget=64)
    second = build_task("duffing", 1, data_seed=20261288, budget=64)

    np.testing.assert_array_equal(first.dev_states, second.dev_states)
    np.testing.assert_array_equal(first.dev_target, second.dev_target)
    np.testing.assert_array_equal(first.holdout_states, second.holdout_states)
    np.testing.assert_array_equal(first.holdout_target, second.holdout_target)
    assert first.truth_names == ("x", "v", "x^3")
    assert first.dev_states.shape == (4 * 240, 2)
    assert first.dev_target.shape == (4 * 240,)
    assert first.holdout_states.shape == (240, 2)

    objective = first.objective()
    assert objective.budget == 64
    assert objective.design.shape[0] == first.dev_states.shape[0]
    assert not hasattr(objective, "holdout_states")
    assert not hasattr(objective, "truth_support")
    assert not hasattr(objective, "truth_coefficients")


def test_holdout_starts_from_a_distinct_initial_condition():
    task = build_task("pendulum", 0, data_seed=20261205)
    assert not np.allclose(task.dev_states[0], task.holdout_states[0])
    assert np.all(np.isfinite(task.dev_states))
    assert np.all(np.isfinite(task.dev_target))
    assert np.all(np.isfinite(task.holdout_states))
    assert np.all(np.isfinite(task.holdout_target))


@pytest.mark.slow
def test_mmlm_qed_proposer_respects_the_shared_objective_fit_budget():
    task = build_task("harmonic", 0, data_seed=20261205, budget=OBJECTIVE_BUDGET)
    proposer = MMLMQEDProposer(screened_top_k=5, depth=2, shots=512)
    result = proposer.run_task(task, seed=101)

    assert result.arm == "mmlm_hubo_qaoa"
    assert result.evaluations <= OBJECTIVE_BUDGET
    assert result.budget == OBJECTIVE_BUDGET
    assert result.status in {"searched", "abstained"}
    if result.status == "searched":
        assert result.best is not None
        assert np.isfinite(result.best.objective)
