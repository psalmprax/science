"""QED-004 data-boundary, RFF derivative and paired-analysis tests."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from apedp_dyn.qed.blind import DevelopmentOnlyTask
from apedp_dyn.qed.tasks import damped_oscillator_task
from apedp_mmlm.classical_rff_qed import RandomFourierTrajectoryModel
from scripts.benchmark_qed_004_unified import (
    DATA_SEED_BASE,
    DQC_TRAINABLE_PARAMETERS,
    FAMILIES,
    RFF_TRAINABLE_PARAMETERS,
    _holm_adjust,
    _paired_family_comparison,
    build_task,
)


def test_development_only_view_has_no_truth_holdout_or_original_task_reference():
    full = damped_oscillator_task(seed=181, budget=48)
    view = DevelopmentOnlyTask.from_discovery_task(full, problem_id="blind-case-00")

    forbidden = (
        "holdout_states",
        "holdout_target",
        "truth_support",
        "truth_coefficients",
        "seed",
        "derivation",
        "original_task",
    )
    assert all(not hasattr(view, field) for field in forbidden)
    assert not hasattr(view, "__dict__")
    assert view.problem_id == "blind-case-00"
    assert view.dev_states is not full.dev_states
    assert view.dev_target is not full.dev_target
    assert view.dev_states.flags.writeable is False
    assert view.dev_target.flags.writeable is False
    with pytest.raises(ValueError):
        view.dev_states[0, 0] = 123.0
    with pytest.raises(FrozenInstanceError):
        view.budget = 10


def test_development_only_view_is_detached_from_later_evaluator_array_mutations():
    full = damped_oscillator_task(seed=183, budget=48)
    expected_states = full.dev_states.copy()
    expected_target = full.dev_target.copy()
    view = DevelopmentOnlyTask.from_discovery_task(full, problem_id="blind-case-01")

    full.dev_states[0, 0] += 100.0
    full.dev_target[0] += 100.0
    np.testing.assert_array_equal(view.dev_states, expected_states)
    np.testing.assert_array_equal(view.dev_target, expected_target)

    objective = view.objective()
    np.testing.assert_array_equal(objective.design, view.library.design_matrix(expected_states))
    np.testing.assert_array_equal(objective.target, expected_target)
    assert objective.budget == view.budget


def test_development_only_view_rejects_bad_problem_ids_and_nonfinite_data():
    full = damped_oscillator_task(seed=191, budget=48)
    with pytest.raises(ValueError, match="opaque identifier"):
        DevelopmentOnlyTask.from_discovery_task(full, problem_id="duffing-family-case-1")
    with pytest.raises(ValueError, match="finite"):
        DevelopmentOnlyTask(
            problem_id="blind-case-02",
            library=full.library,
            dev_states=np.asarray([[0.0, np.nan], [1.0, 2.0]]),
            dev_target=np.asarray([0.0, 1.0]),
            dt=full.dt,
            penalty=full.penalty,
            budget=full.budget,
        )


def test_rff_analytic_time_derivatives_match_independent_central_differences():
    time = np.linspace(0.0, 2.0, 80)
    x0 = np.repeat(np.asarray([-0.7, 0.4]), 40)
    v0 = np.repeat(np.asarray([0.3, -0.2]), 40)
    X = np.column_stack((time, x0, v0))
    y = np.sin(1.7 * time) + 0.2 * x0

    model = RandomFourierTrajectoryModel(n_features=7, gamma=0.75, seed=29)
    model.fit(X, y)
    probes = X[[12, 31, 57]].copy()
    epsilon = 1e-4

    first = model.predict_time_derivative(probes, order=1)
    first_numeric = (
        model.predict(probes + np.asarray([epsilon, 0.0, 0.0]))
        - model.predict(probes - np.asarray([epsilon, 0.0, 0.0]))
    ) / (2.0 * epsilon)
    second = model.predict_time_derivative(probes, order=2)
    second_numeric = (
        model.predict(probes + np.asarray([epsilon, 0.0, 0.0]))
        - 2.0 * model.predict(probes)
        + model.predict(probes - np.asarray([epsilon, 0.0, 0.0]))
    ) / (epsilon**2)

    np.testing.assert_allclose(first, first_numeric, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(second, second_numeric, rtol=2e-3, atol=2e-3)
    assert model.fit_report["training_mode"] == "position_only"
    assert model.fit_report["trainable_parameter_count"] == 8


def test_rff_physics_informed_fit_uses_all_three_observed_channels():
    time = np.linspace(0.0, 2.0, 80)
    x0 = np.repeat(np.asarray([-0.6, 0.5]), 40)
    v0 = np.repeat(np.asarray([0.2, -0.3]), 40)
    X = np.column_stack((time, x0, v0))
    position = np.sin(1.4 * time) + 0.15 * x0
    velocity = 1.4 * np.cos(1.4 * time)
    acceleration = -1.96 * np.sin(1.4 * time)

    model = RandomFourierTrajectoryModel(n_features=7, gamma=0.75, seed=31)
    model.fit(X, position, velocity=velocity, acceleration=acceleration)
    assert model.fit_report["training_mode"] == "physics_informed_position_velocity_acceleration"
    assert model.fit_report["trainable_parameter_count"] == 8
    assert np.isfinite(model.fit_report["position_rmse"])
    assert np.isfinite(model.fit_report["velocity_rmse"])
    assert np.isfinite(model.fit_report["acceleration_rmse"])
    assert np.all(np.isfinite(model.predict(X)))
    assert np.all(np.isfinite(model.predict_time_derivative(X, order=1)))
    assert np.all(np.isfinite(model.predict_time_derivative(X, order=2)))


def test_qed004_data_generation_uses_new_deterministic_seed_family():
    first = build_task("duffing", 1, budget=64)
    second = build_task("duffing", 1, budget=64)
    assert first.seed == DATA_SEED_BASE + 101
    assert first.seed != 20331205 + 101
    assert first.truth_names == ("x", "v", "x^3")
    assert first.dev_states.shape == (4 * 240, 2)
    assert first.holdout_states.shape == (240, 2)
    np.testing.assert_array_equal(first.dev_states, second.dev_states)
    np.testing.assert_array_equal(first.dev_target, second.dev_target)
    np.testing.assert_array_equal(first.holdout_states, second.holdout_states)
    assert np.all(np.isfinite(first.dev_states))
    assert np.all(np.isfinite(first.dev_target))
    assert np.all(np.isfinite(first.holdout_states))
    objective = first.objective()
    assert not hasattr(objective, "holdout_states")
    assert not hasattr(objective, "truth_support")


def test_qed004_model_parameter_counts_are_matched():
    assert DQC_TRAINABLE_PARAMETERS == 8
    assert RFF_TRAINABLE_PARAMETERS == 8
    assert DQC_TRAINABLE_PARAMETERS == RFF_TRAINABLE_PARAMETERS


def test_family_level_comparison_averages_search_seeds_and_systems_within_family():
    rows = []
    outcomes = {
        "family-a": (1.0, 0.0),
        "family-b": (0.0, 1.0),
        "family-c": (0.5, 0.5),
    }
    for family, (candidate_rate, baseline_rate) in outcomes.items():
        for variant in range(3):
            for seed_index in range(2):
                rows.append(
                    {
                        "family": family,
                        "task_id": f"{family}-case-{variant}",
                        "arm": "candidate",
                        "primary_success": seed_index < int(candidate_rate * 2),
                    }
                )
                rows.append(
                    {
                        "family": family,
                        "task_id": f"{family}-case-{variant}",
                        "arm": "baseline",
                        "primary_success": seed_index < int(baseline_rate * 2),
                    }
                )
    result = _paired_family_comparison(rows, "candidate", "baseline")
    assert result["independent_family_units"] == 3
    assert result["candidate_family_wins"] == 1
    assert result["candidate_family_losses"] == 1
    assert result["ties"] == 1
    assert result["statistical_unit"].startswith("equation family")


def test_holm_adjustment_is_monotone_in_sorted_p_values():
    raw = {"a": 0.01, "b": 0.02, "c": 0.5, "d": 0.04}
    adjusted = _holm_adjust(raw)
    ordered = [adjusted[name] for name in sorted(raw, key=raw.get)]
    assert ordered == sorted(ordered)
    assert all(0.0 <= value <= 1.0 for value in adjusted.values())
    assert len(FAMILIES) == 6


def test_qed004_runner_selects_both_physics_informed_model_modes(monkeypatch):
    import scripts.benchmark_qed_004_unified as benchmark

    full = damped_oscillator_task(seed=197, budget=48)
    view = DevelopmentOnlyTask.from_discovery_task(full, problem_id="blind-mode-test")
    observed = {}

    class SpyDQC:
        def __init__(self, **kwargs):
            observed["dqc"] = kwargs

        def run_task(self, task, *, seed, budget):
            observed["dqc_input"] = task
            return "dqc-result"

    class SpyRFF:
        def __init__(self, **kwargs):
            observed["rff"] = kwargs

        def run_task(self, task, *, seed, budget):
            observed["rff_input"] = task
            return "rff-result"

    monkeypatch.setattr(benchmark, "DifferentiableQuantumTrajectoryEquationProposer", SpyDQC)
    monkeypatch.setattr(benchmark, "RandomFourierTrajectoryEquationProposer", SpyRFF)

    assert benchmark._run_arm("dqc_physics_informed", view, 7) == "dqc-result"
    assert benchmark._run_arm("rff_physics_informed", view, 7) == "rff-result"
    assert observed["dqc"]["physics_informed"] is True
    assert observed["rff"]["physics_informed"] is True
    assert observed["dqc_input"] is view
    assert observed["rff_input"] is view


def test_qed004_evaluator_holds_full_task_and_proposer_receives_only_dto(monkeypatch):
    import scripts.benchmark_qed_004_unified as benchmark
    from apedp_dyn.qed.arms import ArmResult

    full = damped_oscillator_task(seed=199, budget=48)
    objective = full.objective(budget=1)
    fit = objective.evaluate(full.truth_support)
    result = ArmResult(
        arm="test-arm",
        status="searched",
        reason="",
        best=fit,
        evaluations=1,
        budget=1,
        seconds=0.01,
        detail={"holdout_accessed": False},
    )
    seen = {}

    def fake_run(name, view, seed):
        seen["view"] = view
        assert isinstance(view, DevelopmentOnlyTask)
        assert not hasattr(view, "holdout_states")
        assert not hasattr(view, "truth_support")
        assert not hasattr(view, "truth_coefficients")
        return result

    def fake_adjudicate(evaluator_task, arm_result, **kwargs):
        seen["evaluator_task"] = evaluator_task
        assert evaluator_task is full
        assert arm_result is result
        return {
            "status": "VALID",
            "recovered": True,
            "checks": [{"passed": True} for _ in range(5)],
            "support": list(full.truth_names),
            "coefficients": list(full.truth_coefficients),
            "holdout_r2": 1.0,
        }

    monkeypatch.setattr(benchmark, "_run_arm", fake_run)
    monkeypatch.setattr(benchmark, "adjudicate", fake_adjudicate)
    row = benchmark._evaluate("test-arm", full, 13, problem_id="blind-evaluator-test")

    assert seen["view"] is not full
    assert seen["evaluator_task"] is full
    assert row["blind_boundary_passed"] is True
    assert row["primary_success"] is True
    assert row["full_five_check_certificate"] is True
