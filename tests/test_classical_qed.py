"""Tests for the analytic classical trajectory control used in QED-003."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.qed.tasks import damped_oscillator_task
import apedp_mmlm.classical_qed as classical_qed
from apedp_mmlm.classical_qed import (
    RandomFourierTrajectoryEquationProposer,
    RandomFourierTrajectoryModel,
)


def test_rff_trajectory_analytic_derivatives_match_the_model_finite_difference():
    rng = np.random.default_rng(20261206)
    X = np.column_stack((
        rng.uniform(0.0, 4.0, 240),
        rng.uniform(-2.0, 2.0, 240),
        rng.uniform(-1.5, 1.5, 240),
    ))
    y = np.cos(1.2 * X[:, 0] + 0.45 * X[:, 1] - 0.3 * X[:, 2]) + 0.1 * X[:, 1]
    model = RandomFourierTrajectoryModel(n_features=7, gamma=0.75, ridge=1e-6, seed=13)
    model.fit(X, y)

    probes = X[:12].copy()
    epsilon = 1e-5
    positive = probes.copy()
    negative = probes.copy()
    positive[:, 0] += epsilon
    negative[:, 0] -= epsilon
    numerical_first = (model.predict(positive) - model.predict(negative)) / (2 * epsilon)
    analytic_first = model.predict_time_derivative(probes, order=1)
    np.testing.assert_allclose(analytic_first, numerical_first, rtol=2e-6, atol=2e-6)

    numerical_second = (
        model.predict_time_derivative(positive, order=1)
        - model.predict_time_derivative(negative, order=1)
    ) / (2 * epsilon)
    analytic_second = model.predict_time_derivative(probes, order=2)
    np.testing.assert_allclose(analytic_second, numerical_second, rtol=2e-5, atol=2e-5)
    assert model.fit_report["trainable_parameter_count"] == 8
    assert model.fit_report["n_features"] == 7


def test_rff_trajectory_model_rejects_bad_shapes_and_unfitted_prediction():
    model = RandomFourierTrajectoryModel(n_features=7)
    with pytest.raises(RuntimeError, match="before prediction"):
        model.predict(np.ones((4, 3)))
    with pytest.raises(ValueError, match="shape"):
        model.fit(np.ones((5, 2)), np.ones(5))
    with pytest.raises(ValueError, match="first and second time derivatives"):
        model.fit(
            np.column_stack((np.linspace(0, 1, 10), np.ones((10, 2)))),
            np.ones(10),
        )
        model.predict_time_derivative(np.ones((2, 3)), order=3)


def test_rff_equation_proposer_uses_shared_support_search_and_observed_refit(monkeypatch):
    task = damped_oscillator_task(seed=67, budget=8)

    def choose_ground_truth(objective, rng):
        objective.evaluate(task.truth_support)
        return {"test_selector": "known_support_for_interface_test"}

    monkeypatch.setattr(classical_qed, "boolean_gp", choose_ground_truth)
    proposer = RandomFourierTrajectoryEquationProposer(
        trajectory_count=1,
        trajectory_length=task.dev_states.shape[0],
        n_features=7,
        gamma=0.75,
    )
    result = proposer.run_task(task, seed=5, budget=8)

    assert result.status == "searched"
    assert result.arm == "rff_trajectory_symbolic_distill"
    assert result.best is not None
    assert result.best.support == task.truth_support
    assert result.evaluations == 2  # one distillation fit + one observed-data refit
    assert result.evaluations <= result.budget
    assert result.detail["holdout_accessed"] is False
    assert result.detail["rff_fit"]["trainable_parameter_count"] == 8
    assert result.detail["objective_fits_accounted"] == 2


def test_rff_proposer_reports_feature_row_work_separately_from_objective_fits(monkeypatch):
    task = damped_oscillator_task(seed=71, budget=8)

    def choose_ground_truth(objective, rng):
        objective.evaluate(task.truth_support)
        return {"test_selector": "known_support_for_accounting_test"}

    monkeypatch.setattr(classical_qed, "boolean_gp", choose_ground_truth)
    proposer = RandomFourierTrajectoryEquationProposer(
        trajectory_count=1,
        trajectory_length=task.dev_states.shape[0],
        n_features=7,
    )
    result = proposer.run_task(task, seed=7, budget=8)
    assert result.detail["rff_fit"]["feature_rows_evaluated_fit"] == len(task.dev_states)
    assert result.detail["rff_fit"]["feature_rows_evaluated_total"] == 4 * len(task.dev_states)
    assert result.detail["objective_fits_accounted"] == result.evaluations
