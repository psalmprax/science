"""Tests for sequential, budgeted experiment-design sessions."""
from __future__ import annotations

import pytest

from apedp_dyn.experiments.sequential_session import (
    CategoricalDiscriminationSession,
    GaussianDiscriminationSession,
)


def test_gaussian_session_updates_posterior_and_consumes_experiment():
    session = GaussianDiscriminationSession(
        predictive_means=[[-1.0, -3.0], [1.0, 3.0]],
        predictive_stds=0.1,
        candidate_points=[0.0, 1.0],
        priors=[0.5, 0.5],
        measurement_noise_std=0.2,
        candidate_ids=["local", "strong"],
        hypothesis_ids=["left", "right"],
        costs=[2.0, 1.0],
        cost_budget=3.0,
    )
    proposal = session.propose()
    assert proposal is not None
    assert proposal.selected[0].candidate_id == "strong"
    assert session.pending_candidate_id == "strong"
    with pytest.raises(RuntimeError, match="must be observed"):
        session.propose()
    with pytest.raises(ValueError, match="does not match"):
        session.observe("local", 0.0)

    posterior = session.observe("strong", 0.0)
    assert posterior == pytest.approx((0.5, 0.5))
    assert session.remaining_candidate_ids == ("local",)
    assert session.history[0].candidate_id == "strong"
    assert session.history[0].prior_probabilities == pytest.approx((0.5, 0.5))
    assert session.remaining_cost_budget == pytest.approx(2.0)

    next_proposal = session.propose()
    assert next_proposal is not None
    assert next_proposal.selected[0].candidate_id == "local"
    session.observe("local", 0.9)
    assert session.posterior_probabilities[1] > 0.999
    assert session.termination_reason is None
    assert session.propose() is None
    assert session.termination_reason == "NO_FEASIBLE_CANDIDATE_WITHIN_BUDGET"


def test_gaussian_session_budget_and_max_experiment_limit():
    session = GaussianDiscriminationSession(
        predictive_means=[[-1.0, -2.0], [1.0, 2.0]],
        predictive_stds=0.1,
        candidate_points=[0.0, 1.0],
        priors=[0.5, 0.5],
        measurement_noise_std=0.1,
        candidate_ids=["cheap", "expensive"],
        costs=[1.0, 10.0],
        max_experiments=1,
        cost_budget=1.0,
    )
    proposal = session.propose()
    assert proposal is not None
    assert proposal.selected[0].candidate_id == "cheap"
    session.observe("cheap", 0.0)
    assert session.propose() is None
    assert session.termination_reason == "MAX_EXPERIMENTS_REACHED"
    assert session.remaining_candidate_ids == ("expensive",)


def test_gaussian_session_invalid_observation_does_not_consume_pending_action():
    session = GaussianDiscriminationSession(
        predictive_means=[[-1.0], [1.0]],
        predictive_stds=0.0,
        candidate_points=[0.0],
        priors=[0.5, 0.5],
        measurement_noise_std=0.1,
        candidate_ids=["only"],
    )
    session.propose()
    with pytest.raises(ValueError, match="numerically impossible"):
        session.observe("only", 1e308)
    assert session.pending_candidate_id == "only"
    assert session.history == ()
    assert session.remaining_candidate_ids == ("only",)
    session.observe("only", 1.0)
    assert session.pending_candidate_id is None
    assert len(session.history) == 1


def test_categorical_session_updates_and_stops_when_budget_is_spent():
    session = CategoricalDiscriminationSession(
        predictive_probabilities=[
            [[0.98, 0.02]],
            [[0.02, 0.98]],
        ],
        candidate_points=[0.0],
        priors=[0.5, 0.5],
        candidate_ids=["assay"],
        hypothesis_ids=["A", "B"],
        outcome_ids=["positive", "negative"],
        costs=2.0,
        cost_budget=2.0,
    )
    proposal = session.propose()
    assert proposal is not None
    assert proposal.selected[0].candidate_id == "assay"
    posterior = session.observe("assay", "positive")
    assert posterior == pytest.approx((0.98, 0.02))
    assert session.history[0].observed_value == "positive"
    assert session.remaining_cost_budget == pytest.approx(0.0)
    assert session.propose() is None
    assert session.termination_reason == "NO_FEASIBLE_CANDIDATE_WITHIN_BUDGET"


def test_categorical_session_rejects_impossible_outcome_without_state_change():
    session = CategoricalDiscriminationSession(
        predictive_probabilities=[
            [[0.8, 0.2, 0.0]],
            [[0.2, 0.8, 0.0]],
        ],
        candidate_points=[0.0],
        priors=[0.5, 0.5],
        candidate_ids=["test"],
        outcome_ids=["positive", "negative", "impossible"],
    )
    result = session.propose()
    assert result is not None
    assert result.status == "PROPOSED"
    assert session.pending_candidate_id == "test"
    with pytest.raises(ValueError, match="zero probability"):
        session.observe("test", "impossible")
    assert session.pending_candidate_id == "test"
    assert session.history == ()
    posterior = session.observe("test", "positive")
    assert posterior == pytest.approx((0.8, 0.2))
    assert session.pending_candidate_id is None
    assert len(session.history) == 1


def test_session_input_budgets_are_validated():
    with pytest.raises(ValueError, match="max_experiments"):
        GaussianDiscriminationSession(
            [[-1.0], [1.0]], 0.1, [0.0], priors=[0.5, 0.5],
            measurement_noise_std=0.1, max_experiments=0,
        )
    with pytest.raises(ValueError, match="cost_budget"):
        CategoricalDiscriminationSession(
            [[[0.9, 0.1]], [[0.1, 0.9]]], [0.0], priors=[0.5, 0.5],
            cost_budget=-1.0,
        )



def test_boolean_cost_budget_is_rejected():
    with pytest.raises(ValueError, match="cost_budget"):
        GaussianDiscriminationSession(
            [[-1.0], [1.0]],
            0.1,
            [0.0],
            priors=[0.5, 0.5],
            measurement_noise_std=0.1,
            cost_budget=True,
        )


def test_session_rejects_numeric_feasibility():
    with pytest.raises(ValueError, match="feasible"):
        CategoricalDiscriminationSession(
            [[[0.9, 0.1]], [[0.1, 0.9]]], [0.0], priors=[0.5, 0.5],
            feasible=[1],
        )
