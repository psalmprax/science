"""Tests for exact finite-outcome hypothesis discrimination."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.experiments.categorical_design import (
    categorical_expected_information_gain_nats,
    design_categorical_experiments,
    update_categorical_hypothesis_posterior,
)


def test_selects_finite_outcome_experiment_that_separates_three_hypotheses():
    probabilities = np.array([
        [[0.5, 0.5], [0.98, 0.02]],
        [[0.5, 0.5], [0.5, 0.5]],
        [[0.5, 0.5], [0.02, 0.98]],
    ])
    result = design_categorical_experiments(
        probabilities,
        candidate_points=[0.0, 1.0],
        priors=[0.2, 0.5, 0.3],
        candidate_ids=["uninformative", "discriminating"],
        hypothesis_ids=["model_a", "model_b", "model_c"],
        outcome_ids=["negative", "positive"],
    )
    assert result.status == "PROPOSED"
    assert result.selected[0].candidate_id == "discriminating"
    assert result.selected[0].expected_information_gain_nats > 0.2
    assert result.selected[0].most_discriminable_pair == ("model_a", "model_c")
    assert result.selected[0].total_variation_separation == pytest.approx(0.96)


def test_identical_categorical_predictions_abstain():
    probabilities = np.array([
        [[0.7, 0.3], [0.2, 0.8]],
        [[0.7, 0.3], [0.2, 0.8]],
        [[0.7, 0.3], [0.2, 0.8]],
    ])
    result = design_categorical_experiments(
        probabilities,
        candidate_points=[0.0, 1.0],
        priors=[0.2, 0.3, 0.5],
    )
    assert result.status == "ABSTAIN_NO_DISCRIMINATING_EXPERIMENT"
    assert result.selected == ()


def test_categorical_bayesian_update_uses_observed_label():
    result = update_categorical_hypothesis_posterior(
        [1.0, 1.0, 1.0],
        [[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]],
        "positive",
        hypothesis_ids=["high", "middle", "low"],
        outcome_ids=["positive", "negative"],
    )
    assert result.observed_outcome == "positive"
    assert result.probabilities[0] == pytest.approx(0.6)
    assert sum(result.probabilities) == pytest.approx(1.0)


def test_categorical_design_respects_cost_feasibility_and_diversity():
    probabilities = np.array([
        [[0.98, 0.02], [0.98, 0.02], [0.98, 0.02]],
        [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        [[0.02, 0.98], [0.02, 0.98], [0.02, 0.98]],
    ])
    result = design_categorical_experiments(
        probabilities,
        candidate_points=[0.0, 0.2, 0.8],
        priors=[1 / 3, 1 / 3, 1 / 3],
        candidate_ids=["blocked", "nearby", "distant"],
        costs=[0.01, 1.0, 2.0],
        feasible=[False, True, True],
        n_select=2,
        min_distance=1.0,
    )
    assert len(result.selected) == 1
    assert result.selected[0].candidate_id == "nearby"
    assert all(option.candidate_id != "blocked" for option in result.ranked_options)


def test_categorical_eig_is_bounded_by_prior_entropy():
    prior = np.array([0.2, 0.5, 0.3])
    probabilities = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    information = categorical_expected_information_gain_nats(probabilities, prior)
    entropy = -float(np.sum(prior * np.log(prior)))
    assert information <= entropy + 1e-12
    assert information >= 0.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"costs": [1.0, 0.0]}, "costs"),
        ({"n_select": 0}, "n_select"),
        ({"min_distance": -1.0}, "min_distance"),
        ({"minimum_information_gain_nats": -1.0}, "minimum_information_gain_nats"),
        ({"feasible": [0, 1]}, "feasible"),
    ],
)
def test_invalid_categorical_design_controls_fail_closed(kwargs, message):
    base = {
        "predictive_probabilities": [
            [[0.9, 0.1], [0.8, 0.2]],
            [[0.1, 0.9], [0.2, 0.8]],
        ],
        "candidate_points": [0.0, 1.0],
        "priors": [0.5, 0.5],
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        design_categorical_experiments(**base)


def test_invalid_probability_distributions_and_impossible_observations_rejected():
    with pytest.raises(ValueError, match="sum to one"):
        design_categorical_experiments(
            [[[0.7, 0.7]], [[0.5, 0.5]]],
            [0.0],
            priors=[0.5, 0.5],
        )
    with pytest.raises(ValueError, match="zero probability"):
        update_categorical_hypothesis_posterior(
            [0.5, 0.5],
            [[1.0, 0.0], [1.0, 0.0]],
            "negative",
            outcome_ids=["positive", "negative"],
        )
