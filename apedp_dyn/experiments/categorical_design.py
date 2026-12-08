"""Exact expected-information-gain design for discrete scientific outcomes.

Use when a domain adapter predicts probabilities over a finite outcome set for
each competing hypothesis and candidate experiment.

Status: experimental.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CategoricalExperimentOption:
    """One finite-outcome experiment proposal and its diagnostics."""

    candidate_index: int
    candidate_id: str
    point: tuple[float, ...]
    expected_information_gain_nats: float
    utility_nats_per_cost: float
    most_discriminable_pair: tuple[str, str] | None
    total_variation_separation: float


@dataclass(frozen=True)
class CategoricalDesignResult:
    """Proposal-only result for finite-outcome experiment design."""

    status: str
    hypothesis_ids: tuple[str, ...]
    outcome_ids: tuple[str, ...]
    prior_probabilities: tuple[float, ...]
    selected: tuple[CategoricalExperimentOption, ...]
    ranked_options: tuple[CategoricalExperimentOption, ...]
    requested_count: int
    feasible_candidate_count: int
    minimum_information_gain_nats: float
    selection_method: str = "exact_categorical_marginal_eig_with_geometric_diversity"


@dataclass(frozen=True)
class CategoricalHypothesisPosterior:
    """Posterior model weights after one finite observed outcome."""

    hypothesis_ids: tuple[str, ...]
    outcome_ids: tuple[str, ...]
    probabilities: tuple[float, ...]
    observed_outcome: str
    log_evidence: float


def _normalise_prior(priors: Sequence[float], hypothesis_count: int) -> NDArray[np.float64]:
    prior: NDArray[np.float64] = np.asarray(priors, dtype=float)
    if prior.shape != (hypothesis_count,) or not np.all(np.isfinite(prior)):
        raise ValueError("priors must be a finite vector with one value per hypothesis")
    if np.any(prior < 0.0) or not np.any(prior > 0.0):
        raise ValueError("priors must be non-negative with positive total mass")
    total = float(prior.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("priors must have a finite positive sum")
    return prior / total


def categorical_expected_information_gain_nats(
    conditional_probabilities: Sequence[Sequence[float]] | np.ndarray,
    priors: Sequence[float],
) -> float:
    """Compute exact I(H;Y) for finite outcomes from P(Y | H).

    conditional_probabilities has shape (hypotheses, outcomes). Each row must
    be a normalised probability distribution. The finite sum is exact up to
    floating-point arithmetic; no quadrature or Monte Carlo is used.
    """
    likelihoods: NDArray[np.float64] = np.asarray(conditional_probabilities, dtype=float)
    if likelihoods.ndim != 2 or likelihoods.shape[0] < 2 or likelihoods.shape[1] < 2:
        raise ValueError("conditional_probabilities must have shape (H >= 2, O >= 2)")
    if not np.all(np.isfinite(likelihoods)) or np.any(likelihoods < 0.0):
        raise ValueError("conditional probabilities must be finite and non-negative")
    row_sums = likelihoods.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=1e-9, atol=1e-12):
        raise ValueError("each hypothesis outcome distribution must sum to one")

    prior = _normalise_prior(priors, likelihoods.shape[0])
    if np.count_nonzero(prior) <= 1:
        return 0.0
    marginal = prior @ likelihoods
    log_marginal = np.zeros_like(marginal)
    positive_marginal = marginal > 0.0
    log_marginal[positive_marginal] = np.log(marginal[positive_marginal])
    terms = np.zeros_like(likelihoods)
    valid = (likelihoods > 0.0) & positive_marginal[None, :]
    broadcast_log_marginal = np.broadcast_to(log_marginal, likelihoods.shape)
    terms[valid] = likelihoods[valid] * (
        np.log(likelihoods[valid]) - broadcast_log_marginal[valid]
    )
    per_hypothesis_kl = terms.sum(axis=1)
    return max(0.0, float(np.dot(prior, per_hypothesis_kl)))


def _labels(
    values: Sequence[str] | None,
    count: int,
    prefix: str,
    name: str,
) -> tuple[str, ...]:
    if values is None:
        return tuple(f"{prefix}_{index}" for index in range(count))
    result = tuple(str(value) for value in values)
    if len(result) != count or any(not value.strip() for value in result):
        raise ValueError(f"{name} must contain one non-empty label per item")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return result


def _positive_vector(values: Sequence[float] | float, count: int, name: str) -> NDArray[np.float64]:
    array: NDArray[np.float64] = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = np.full(count, float(array))
    else:
        array = array.reshape(-1)
    if array.shape != (count,) or not np.all(np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must be a finite positive scalar or one value per candidate")
    return array


def _points(values: Sequence[float] | Sequence[Sequence[float]] | np.ndarray, count: int) -> NDArray[np.float64]:
    points: NDArray[np.float64] = np.asarray(values, dtype=float)
    if points.ndim == 1:
        points = points.reshape(-1, 1)
    if points.ndim != 2 or points.shape[0] != count or points.shape[1] < 1:
        raise ValueError("candidate_points must have shape (A,) or (A, D)")
    if not np.all(np.isfinite(points)):
        raise ValueError("candidate_points must contain only finite coordinates")
    return points


def _best_pair(
    conditional: np.ndarray,
    hypothesis_ids: tuple[str, ...],
    prior: np.ndarray,
) -> tuple[tuple[str, str] | None, float]:
    active = [index for index, probability in enumerate(prior) if probability > 0.0]
    best_pair: tuple[str, str] | None = None
    best_tv = -1.0
    for left, right in combinations(active, 2):
        total_variation = 0.5 * float(np.abs(conditional[left] - conditional[right]).sum())
        if total_variation > best_tv:
            best_tv = total_variation
            best_pair = (hypothesis_ids[left], hypothesis_ids[right])
    return best_pair, max(0.0, best_tv)


def design_categorical_experiments(
    predictive_probabilities: Sequence[Sequence[Sequence[float]]] | np.ndarray,
    candidate_points: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    priors: Sequence[float],
    candidate_ids: Sequence[str] | None = None,
    hypothesis_ids: Sequence[str] | None = None,
    outcome_ids: Sequence[str] | None = None,
    costs: Sequence[float] | float | None = None,
    feasible: Sequence[bool] | None = None,
    n_select: int = 1,
    min_distance: float = 0.0,
    minimum_information_gain_nats: float = 1e-12,
) -> CategoricalDesignResult:
    """Choose finite-outcome experiments that best distinguish hypotheses.

    predictive_probabilities has shape (H, A, O), where each H/A row is a
    probability distribution over the same O outcome labels. Noise and all
    domain uncertainty must already be represented in those probabilities.
    Ranking utility is exact EIG divided by positive relative experiment cost.
    """
    probabilities: NDArray[np.float64] = np.asarray(predictive_probabilities, dtype=float)
    if (
        probabilities.ndim != 3
        or probabilities.shape[0] < 2
        or probabilities.shape[1] < 1
        or probabilities.shape[2] < 2
    ):
        raise ValueError("predictive_probabilities must have shape (H >= 2, A >= 1, O >= 2)")
    hypothesis_count, action_count, outcome_count = probabilities.shape
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError("predictive probabilities must be finite and non-negative")
    if not np.allclose(probabilities.sum(axis=2), 1.0, rtol=1e-9, atol=1e-12):
        raise ValueError("each hypothesis/action outcome distribution must sum to one")

    prior = _normalise_prior(priors, hypothesis_count)
    points = _points(candidate_points, action_count)
    cids = _labels(candidate_ids, action_count, "experiment", "candidate_ids")
    hids = _labels(hypothesis_ids, hypothesis_count, "hypothesis", "hypothesis_ids")
    oids = _labels(outcome_ids, outcome_count, "outcome", "outcome_ids")
    action_costs = (
        np.ones(action_count, dtype=float)
        if costs is None
        else _positive_vector(costs, action_count, "costs")
    )
    if feasible is None:
        feasibility: NDArray[np.bool_] = np.ones(action_count, dtype=bool)
    else:
        raw_feasibility: NDArray[np.bool_] = np.asarray(feasible, dtype=bool)
        if raw_feasibility.shape != (action_count,) or raw_feasibility.dtype.kind != "b":
            raise ValueError("feasible must contain one boolean per candidate")
        feasibility = raw_feasibility

    if isinstance(n_select, bool) or not isinstance(n_select, int) or n_select < 1:
        raise ValueError("n_select must be a positive integer")
    if not np.isfinite(min_distance) or min_distance < 0.0:
        raise ValueError("min_distance must be finite and non-negative")
    if not np.isfinite(minimum_information_gain_nats) or minimum_information_gain_nats < 0.0:
        raise ValueError("minimum_information_gain_nats must be finite and non-negative")

    ranked: list[CategoricalExperimentOption] = []
    for action_index in range(action_count):
        if not feasibility[action_index]:
            continue
        conditional = probabilities[:, action_index, :]
        eig = categorical_expected_information_gain_nats(conditional, prior.tolist())
        if eig <= minimum_information_gain_nats:
            continue
        pair, total_variation = _best_pair(conditional, hids, prior)
        ranked.append(
            CategoricalExperimentOption(
                candidate_index=action_index,
                candidate_id=cids[action_index],
                point=tuple(float(value) for value in points[action_index]),
                expected_information_gain_nats=eig,
                utility_nats_per_cost=eig / float(action_costs[action_index]),
                most_discriminable_pair=pair,
                total_variation_separation=total_variation,
            )
        )

    ranked.sort(
        key=lambda option: (
            -option.utility_nats_per_cost,
            -option.expected_information_gain_nats,
            option.candidate_id,
            option.candidate_index,
        )
    )
    selected: list[CategoricalExperimentOption] = []
    for option in ranked:
        point = points[option.candidate_index]
        if all(
            float(np.linalg.norm(point - points[chosen.candidate_index])) >= min_distance
            for chosen in selected
        ):
            selected.append(option)
            if len(selected) == n_select:
                break

    return CategoricalDesignResult(
        status="PROPOSED" if selected else "ABSTAIN_NO_DISCRIMINATING_EXPERIMENT",
        hypothesis_ids=hids,
        outcome_ids=oids,
        prior_probabilities=tuple(float(value) for value in prior),
        selected=tuple(selected),
        ranked_options=tuple(ranked),
        requested_count=n_select,
        feasible_candidate_count=int(feasibility.sum()),
        minimum_information_gain_nats=float(minimum_information_gain_nats),
    )


def update_categorical_hypothesis_posterior(
    priors: Sequence[float],
    predictive_probabilities: Sequence[Sequence[float]] | np.ndarray,
    observed_outcome: str | int,
    *,
    hypothesis_ids: Sequence[str] | None = None,
    outcome_ids: Sequence[str] | None = None,
) -> CategoricalHypothesisPosterior:
    """Update hypothesis probabilities after observing one categorical outcome."""
    probabilities: NDArray[np.float64] = np.asarray(predictive_probabilities, dtype=float)
    if (
        probabilities.ndim != 2
        or probabilities.shape[0] < 2
        or probabilities.shape[1] < 2
        or not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0.0)
    ):
        raise ValueError("predictive_probabilities must be a finite non-negative H x O matrix")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-9, atol=1e-12):
        raise ValueError("each hypothesis outcome distribution must sum to one")

    hypothesis_count, outcome_count = probabilities.shape
    prior = _normalise_prior(priors, hypothesis_count)
    hids = _labels(hypothesis_ids, hypothesis_count, "hypothesis", "hypothesis_ids")
    oids = _labels(outcome_ids, outcome_count, "outcome", "outcome_ids")

    if isinstance(observed_outcome, bool):
        raise ValueError("observed_outcome must be an outcome label or integer index")
    if isinstance(observed_outcome, int):
        outcome_index = observed_outcome
        if not 0 <= outcome_index < outcome_count:
            raise ValueError("observed outcome index is outside the outcome range")
    elif isinstance(observed_outcome, str):
        if observed_outcome not in oids:
            raise ValueError("observed outcome label is not in outcome_ids")
        outcome_index = oids.index(observed_outcome)
    else:
        raise ValueError("observed_outcome must be an outcome label or integer index")

    likelihood = probabilities[:, outcome_index]
    joint = prior * likelihood
    evidence = float(joint.sum())
    if not np.isfinite(evidence) or evidence <= 0.0:
        raise ValueError("observed outcome has zero probability under every positive-prior hypothesis")
    posterior = joint / evidence
    return CategoricalHypothesisPosterior(
        hypothesis_ids=hids,
        outcome_ids=oids,
        probabilities=tuple(float(value) for value in posterior),
        observed_outcome=oids[outcome_index],
        log_evidence=float(np.log(evidence)),
    )
