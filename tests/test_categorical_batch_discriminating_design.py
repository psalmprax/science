"""Tests for exact joint categorical batch experiment design."""
from __future__ import annotations

import math

import numpy as np
import pytest

from apedp_dyn.experiments.categorical_batch_design import (
    design_categorical_batches,
    update_categorical_batch_hypothesis_posterior,
)


def _complementary_sensor_probabilities() -> np.ndarray:
    # Four equally likely hypotheses encode two independent binary features.
    # Candidate 0 measures feature one, candidate 1 repeats it, candidate 2
    # measures feature two. The first pair is redundant; either other pair
    # identifies all four hypotheses from the joint outcome.
    return np.array(
        [
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
            [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        ]
    )


def test_joint_batch_eig_detects_complementarity_and_avoids_redundancy():
    result = design_categorical_batches(
        _complementary_sensor_probabilities(),
        candidate_points=[0.0, 0.5, 1.0],
        priors=[0.25, 0.25, 0.25, 0.25],
        batch_size=2,
        candidate_ids=["sensor_a", "sensor_a_duplicate", "sensor_b"],
        hypothesis_ids=["h00", "h01", "h10", "h11"],
    )

    assert result.status == "PROPOSED"
    assert result.selected is not None
    assert result.selected.candidate_ids == ("sensor_a", "sensor_b")
    assert result.selected.expected_information_gain_nats == pytest.approx(math.log(4.0))
    redundant = next(
        option
        for option in result.ranked_options
        if option.candidate_ids == ("sensor_a", "sensor_a_duplicate")
    )
    assert redundant.expected_information_gain_nats == pytest.approx(math.log(2.0))
    assert result.evaluated_batch_count == 3


def test_joint_batch_posterior_uses_actual_joint_observation():
    probabilities = _complementary_sensor_probabilities()
    posterior = update_categorical_batch_hypothesis_posterior(
        priors=[0.25, 0.25, 0.25, 0.25],
        predictive_probabilities=probabilities,
        candidate_indices=[0, 2],
        observed_outcomes=[1, 0],
        hypothesis_ids=["h00", "h01", "h10", "h11"],
        candidate_ids=["sensor_a", "sensor_a_duplicate", "sensor_b"],
    )

    assert posterior.candidate_ids == ("sensor_a", "sensor_b")
    assert posterior.observed_outcomes == (1, 0)
    assert posterior.probabilities == pytest.approx((0.0, 0.0, 1.0, 0.0))


def test_joint_batch_abstains_when_all_hypotheses_are_identical():
    probabilities = np.array(
        [
            [[0.8, 0.2], [0.3, 0.7]],
            [[0.8, 0.2], [0.3, 0.7]],
            [[0.8, 0.2], [0.3, 0.7]],
        ]
    )
    result = design_categorical_batches(
        probabilities, [0.0, 1.0], priors=[0.2, 0.3, 0.5], batch_size=2
    )
    assert result.status == "ABSTAIN_NO_DISCRIMINATING_BATCH"
    assert result.selected is None
    assert result.ranked_options == ()


def test_batch_respects_cost_budget_feasibility_and_pairwise_distance():
    probabilities = np.array(
        [
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        ]
    )
    result = design_categorical_batches(
        probabilities,
        candidate_points=[0.0, 0.1, 1.0],
        priors=[0.5, 0.5],
        batch_size=2,
        candidate_ids=["a", "b", "c"],
        costs=[1.0, 3.0, 1.0],
        feasible=[True, True, True],
        cost_budget=2.0,
        min_distance=0.5,
    )
    assert result.selected is not None
    assert result.selected.candidate_ids == ("a", "c")
    assert result.selected.total_cost == pytest.approx(2.0)


def test_batch_abstains_when_no_feasible_batch_fits_cost_budget():
    probabilities = np.array(
        [
            [[1.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [0.0, 1.0]],
        ]
    )
    result = design_categorical_batches(
        probabilities,
        [0.0, 1.0],
        priors=[0.5, 0.5],
        batch_size=2,
        costs=[2.0, 2.0],
        cost_budget=3.0,
    )
    assert result.status == "ABSTAIN_NO_FEASIBLE_BATCH"
    assert result.selected is None
    assert result.evaluated_batch_count == 0


def test_batch_search_fails_closed_when_combinatorial_cap_is_exceeded():
    probabilities = np.tile(np.array([[[0.8, 0.2]], [[0.2, 0.8]]]), (1, 3, 1))
    with pytest.raises(ValueError, match="maximum_batch_combinations"):
        design_categorical_batches(
            probabilities,
            [0.0, 1.0, 2.0],
            priors=[0.5, 0.5],
            batch_size=2,
            maximum_batch_combinations=2,
        )


def test_batch_search_fails_closed_when_joint_outcome_cap_is_exceeded():
    probabilities = np.tile(np.array([[[0.8, 0.2]], [[0.2, 0.8]]]), (1, 3, 1))
    with pytest.raises(ValueError, match="maximum_joint_outcomes"):
        design_categorical_batches(
            probabilities,
            [0.0, 1.0, 2.0],
            priors=[0.5, 0.5],
            batch_size=3,
            maximum_batch_combinations=10,
            maximum_joint_outcomes=7,
        )


def test_impossible_joint_observation_fails_closed():
    probabilities = np.array(
        [
            [[1.0, 0.0]],
            [[1.0, 0.0]],
        ]
    )
    with pytest.raises(ValueError, match="zero probability"):
        update_categorical_batch_hypothesis_posterior(
            priors=[0.5, 0.5],
            predictive_probabilities=probabilities,
            candidate_indices=[0],
            observed_outcomes=[1],
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": True}, "batch_size"),
        ({"min_distance": -1.0}, "min_distance"),
        ({"cost_budget": -1.0}, "cost_budget"),
        ({"feasible": [0, 1]}, "feasible"),
    ],
)
def test_invalid_batch_controls_fail_closed(kwargs, message):
    probabilities = np.array(
        [
            [[0.9, 0.1], [0.8, 0.2]],
            [[0.1, 0.9], [0.2, 0.8]],
        ]
    )
    arguments = {
        "predictive_probabilities": probabilities,
        "candidate_points": [0.0, 1.0],
        "priors": [0.5, 0.5],
        "batch_size": 1,
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        design_categorical_batches(**arguments)
