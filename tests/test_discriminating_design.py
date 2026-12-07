"""Tests for general multi-hypothesis, information-gain experiment design."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.experiments.discriminating_design import (
    design_discriminating_experiments,
    update_hypothesis_posterior,
)


def test_selects_experiment_that_separates_three_competing_hypotheses():
    means = np.array([
        [0.0, -3.0],
        [0.0, 0.0],
        [0.0, 3.0],
    ])
    result = design_discriminating_experiments(
        means,
        np.full_like(means, 0.2),
        candidate_points=[0.0, 1.0],
        priors=[0.2, 0.5, 0.3],
        measurement_noise_std=0.2,
        candidate_ids=["uninformative", "separating"],
        hypothesis_ids=["model_a", "model_b", "model_c"],
    )
    assert result.status == "PROPOSED"
    assert result.selected[0].candidate_id == "separating"
    assert result.selected[0].expected_information_gain_nats > 0.5
    assert result.selected[0].most_discriminable_pair is not None
    assert result.selected[0].most_discriminable_pair[0] == "model_a"


def test_identical_hypotheses_cause_explicit_abstention():
    means = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    result = design_discriminating_experiments(
        means,
        np.zeros_like(means),
        candidate_points=[0.0, 1.0],
        priors=[0.2, 0.3, 0.5],
        measurement_noise_std=0.1,
    )
    assert result.status == "ABSTAIN_NO_DISCRIMINATING_EXPERIMENT"
    assert result.selected == ()
    assert result.ranked_options == ()


def test_bayesian_update_moves_weight_toward_hypothesis_matching_observation():
    result = update_hypothesis_posterior(
        [1.0, 1.0, 1.0],
        [-2.0, 0.0, 2.0],
        [0.1, 0.1, 0.1],
        measurement_noise_std=0.2,
        observed_value=1.9,
        hypothesis_ids=["left", "middle", "right"],
    )
    assert result.hypothesis_ids == ("left", "middle", "right")
    assert result.probabilities[2] > 0.999
    assert sum(result.probabilities) == pytest.approx(1.0)
    assert np.isfinite(result.log_evidence)


def test_cost_feasibility_and_geometric_diversity_are_respected():
    means = np.array([
        [-2.0, -2.0, -2.0],
        [0.0, 0.0, 0.0],
        [2.0, 2.0, 2.0],
    ])
    result = design_discriminating_experiments(
        means,
        np.full_like(means, 0.15),
        candidate_points=[0.0, 0.2, 0.8],
        priors=[1 / 3, 1 / 3, 1 / 3],
        measurement_noise_std=0.15,
        candidate_ids=["infeasible", "nearby", "distant"],
        costs=[0.001, 1.0, 3.0],
        feasible=[False, True, True],
        n_select=2,
        min_distance=1.0,
    )
    assert len(result.selected) == 1
    assert result.selected[0].candidate_id == "nearby"
    assert all(option.candidate_id != "infeasible" for option in result.ranked_options)


def test_cost_changes_ranking_without_rewriting_information_gain():
    means = np.array([
        [-1.0, -2.0],
        [0.0, 0.0],
        [1.0, 2.0],
    ])
    result = design_discriminating_experiments(
        means,
        np.full_like(means, 0.2),
        candidate_points=[0.0, 1.0],
        priors=[1 / 3, 1 / 3, 1 / 3],
        measurement_noise_std=0.2,
        costs=[1.0, 100.0],
    )
    assert result.ranked_options[0].candidate_id == "experiment_0"
    assert (
        result.ranked_options[0].expected_information_gain_nats
        < result.ranked_options[1].expected_information_gain_nats
    )


def test_deterministic_for_fixed_predictions_and_stable_tie_breaking():
    means = np.array([[-1.0, -1.0], [1.0, 1.0]])
    kwargs = {
        "predictive_means": means,
        "predictive_stds": np.full_like(means, 0.1),
        "candidate_points": [0.0, 1.0],
        "priors": [0.5, 0.5],
        "measurement_noise_std": 0.1,
        "candidate_ids": ["b", "a"],
    }
    first = design_discriminating_experiments(**kwargs)
    second = design_discriminating_experiments(**kwargs)
    assert first == second
    assert first.selected[0].candidate_id == "a"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"measurement_noise_std": 0.0}, "measurement_noise_std"),
        ({"costs": [1.0, 0.0]}, "costs"),
        ({"n_select": 0}, "n_select"),
        ({"quadrature_order": 4}, "quadrature_order"),
        ({"min_distance": -1.0}, "min_distance"),
        ({"minimum_information_gain_nats": -1.0}, "minimum_information_gain_nats"),
    ],
)
def test_invalid_design_settings_fail_closed(kwargs, message):
    base = {
        "predictive_means": [[-1.0, -1.0], [1.0, 1.0]],
        "predictive_stds": [[0.1, 0.1], [0.1, 0.1]],
        "candidate_points": [0.0, 1.0],
        "priors": [0.5, 0.5],
        "measurement_noise_std": 0.1,
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        design_discriminating_experiments(**base)


def test_invalid_predictive_shapes_and_priors_are_rejected():
    with pytest.raises(ValueError, match="predictive_means"):
        design_discriminating_experiments(
            [[1.0, 2.0]], [[0.1, 0.1]], [0.0, 1.0],
            priors=[1.0], measurement_noise_std=0.1,
        )
    with pytest.raises(ValueError, match="predictive_stds"):
        design_discriminating_experiments(
            [[1.0], [2.0]], [[0.1], [-0.1]], [0.0],
            priors=[0.5, 0.5], measurement_noise_std=0.1,
        )
    with pytest.raises(ValueError, match="priors"):
        design_discriminating_experiments(
            [[1.0], [2.0]], [[0.1], [0.1]], [0.0],
            priors=[0.0, 0.0], measurement_noise_std=0.1,
        )
    with pytest.raises(ValueError, match="candidate_ids"):
        design_discriminating_experiments(
            [[1.0, 2.0], [2.0, 3.0]], [[0.1, 0.1], [0.1, 0.1]], [0.0, 1.0],
            priors=[0.5, 0.5], measurement_noise_std=0.1,
            candidate_ids=["same", "same"],
        )


def test_no_information_when_only_one_hypothesis_has_prior_mass():
    result = design_discriminating_experiments(
        [[-2.0], [0.0], [2.0]],
        [[0.1], [0.1], [0.1]],
        [0.0],
        priors=[0.0, 1.0, 0.0],
        measurement_noise_std=0.1,
    )
    assert result.status == "ABSTAIN_NO_DISCRIMINATING_EXPERIMENT"



def test_information_gain_is_bounded_by_prior_model_entropy():
    prior = np.array([0.2, 0.5, 0.3])
    means = np.array([[-20.0], [0.0], [20.0]])
    result = design_discriminating_experiments(
        means,
        np.zeros_like(means),
        candidate_points=[0.0],
        priors=prior,
        measurement_noise_std=0.1,
    )
    prior_entropy = -float(np.sum(prior * np.log(prior)))
    information_gain = result.selected[0].expected_information_gain_nats
    assert information_gain <= prior_entropy + 1e-5
    assert information_gain >= prior_entropy - 1e-3


def test_non_boolean_feasibility_mask_is_rejected():
    with pytest.raises(ValueError, match="feasible"):
        design_discriminating_experiments(
            [[-1.0], [1.0]],
            [[0.1], [0.1]],
            [0.0],
            priors=[0.5, 0.5],
            measurement_noise_std=0.1,
            feasible=[0, 1],
        )



def test_gaussian_posterior_update_rejects_numerically_impossible_observation():
    with pytest.raises(ValueError, match="numerically impossible"):
        update_hypothesis_posterior(
            [0.5, 0.5],
            [-1.0, 1.0],
            [0.0, 0.0],
            measurement_noise_std=0.1,
            observed_value=1e308,
        )



def test_gaussian_quadrature_eig_matches_independent_monte_carlo_estimate():
    prior = np.array([0.2, 0.5, 0.3])
    means = np.array([-1.0, 0.0, 1.0])
    predictive_std = 0.2
    measurement_noise = 0.2
    result = design_discriminating_experiments(
        means.reshape(3, 1),
        np.full((3, 1), predictive_std),
        [0.0],
        priors=prior,
        measurement_noise_std=measurement_noise,
    )
    quadrature_eig = result.selected[0].expected_information_gain_nats

    # Independent simulation: draw the hidden model and observation, then
    # estimate E[log p(Y | H) - log p(Y)] without using the quadrature routine.
    rng = np.random.default_rng(20261207)
    draws = 40000
    hidden = rng.choice(len(prior), size=draws, p=prior)
    total_std = np.sqrt(predictive_std**2 + measurement_noise**2)
    observations = rng.normal(means[hidden], total_std)
    log_likelihood = (
        -0.5 * ((observations[None, :] - means[:, None]) / total_std) ** 2
        - np.log(total_std)
        - 0.5 * np.log(2.0 * np.pi)
    )
    log_joint = np.log(prior)[:, None] + log_likelihood
    max_log_joint = np.max(log_joint, axis=0)
    log_marginal = max_log_joint + np.log(
        np.exp(log_joint - max_log_joint[None, :]).sum(axis=0)
    )
    monte_carlo_eig = float(
        np.mean(log_likelihood[hidden, np.arange(draws)] - log_marginal)
    )
    assert abs(monte_carlo_eig - quadrature_eig) < 0.02


def test_gaussian_eig_is_invariant_to_shift_and_rescaling_of_units():
    means = np.array([[-1.0], [0.0], [1.0]])
    stds = np.full_like(means, 0.2)
    base = design_discriminating_experiments(
        means, stds, [0.0], priors=[0.2, 0.5, 0.3], measurement_noise_std=0.2
    )
    shifted = design_discriminating_experiments(
        means + 120.0,
        stds,
        [0.0],
        priors=[0.2, 0.5, 0.3],
        measurement_noise_std=0.2,
    )
    rescaled = design_discriminating_experiments(
        means * 1000.0,
        stds * 1000.0,
        [0.0],
        priors=[0.2, 0.5, 0.3],
        measurement_noise_std=200.0,
    )
    base_eig = base.selected[0].expected_information_gain_nats
    assert shifted.selected[0].expected_information_gain_nats == pytest.approx(base_eig)
    assert rescaled.selected[0].expected_information_gain_nats == pytest.approx(base_eig)


def test_more_measurement_noise_does_not_increase_information_gain_in_fixed_gaussian_case():
    means = np.array([[-1.0], [0.0], [1.0]])
    stds = np.full_like(means, 0.2)
    low_noise = design_discriminating_experiments(
        means, stds, [0.0], priors=[0.2, 0.5, 0.3], measurement_noise_std=0.1
    )
    high_noise = design_discriminating_experiments(
        means, stds, [0.0], priors=[0.2, 0.5, 0.3], measurement_noise_std=0.8
    )
    assert (
        low_noise.selected[0].expected_information_gain_nats
        > high_noise.selected[0].expected_information_gain_nats
    )



def test_zero_prior_models_are_excluded_from_gaussian_information_and_moments():
    means = np.array([[-1.0], [1.0], [1e308]])
    stds = np.array([[0.1], [0.1], [1e308]])
    result = design_discriminating_experiments(
        means,
        stds,
        [0.0],
        priors=[0.5, 0.5, 0.0],
        measurement_noise_std=0.1,
    )
    assert result.status == "PROPOSED"
    option = result.selected[0]
    assert np.isfinite(option.expected_information_gain_nats)
    assert np.isfinite(option.expected_observation_std)
    assert option.most_discriminable_pair == ("hypothesis_0", "hypothesis_1")
