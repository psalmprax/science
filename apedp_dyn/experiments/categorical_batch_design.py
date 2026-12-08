"""Exact joint finite-categorical batch design under conditional independence.

Unlike greedy selection of individually informative experiments, this module
scores the joint outcome of a complete batch. It can detect complementarity
and avoid double-counting redundant measurements.

Assumption: observations are conditionally independent given each hypothesis.
Correlated outcomes require a domain-supplied joint likelihood and are not
supported by this API.

Status: experimental.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from .categorical_design import categorical_expected_information_gain_nats


@dataclass(frozen=True)
class CategoricalBatchOption:
    """One joint finite-outcome batch and its information diagnostics."""

    candidate_indices: tuple[int, ...]
    candidate_ids: tuple[str, ...]
    points: tuple[tuple[float, ...], ...]
    expected_information_gain_nats: float
    total_cost: float
    utility_nats_per_cost: float
    joint_outcome_count: int
    most_discriminable_pair: tuple[str, str] | None
    total_variation_separation: float


@dataclass(frozen=True)
class CategoricalBatchDesignResult:
    """Proposal-only result from exact joint categorical batch selection."""

    status: str
    hypothesis_ids: tuple[str, ...]
    prior_probabilities: tuple[float, ...]
    selected: CategoricalBatchOption | None
    ranked_options: tuple[CategoricalBatchOption, ...]
    batch_size: int
    feasible_candidate_count: int
    evaluated_batch_count: int
    minimum_information_gain_nats: float
    selection_method: str = "exact_joint_categorical_eig_under_conditional_independence"


@dataclass(frozen=True)
class CategoricalBatchHypothesisPosterior:
    """Posterior after observing the outcomes of a complete experiment batch."""

    hypothesis_ids: tuple[str, ...]
    probabilities: tuple[float, ...]
    candidate_ids: tuple[str, ...]
    observed_outcomes: tuple[int, ...]
    log_evidence: float


def _normalise_prior(priors: Sequence[float], count: int) -> NDArray[np.float64]:
    prior: NDArray[np.float64] = np.asarray(priors, dtype=float)
    if prior.shape != (count,) or not np.all(np.isfinite(prior)):
        raise ValueError("priors must be a finite vector with one value per hypothesis")
    if np.any(prior < 0.0):
        raise ValueError("priors must be non-negative")
    total = float(prior.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("priors must have a finite positive sum")
    return prior / total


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


def _positive_costs(values: Sequence[float] | float | None, count: int) -> NDArray[np.float64]:
    if values is None:
        return np.ones(count, dtype=float)
    costs: NDArray[np.float64] = np.asarray(values, dtype=float)
    if costs.ndim == 0:
        costs = np.full(count, float(costs))
    else:
        costs = costs.reshape(-1)
    if costs.shape != (count,) or not np.all(np.isfinite(costs)) or np.any(costs <= 0.0):
        raise ValueError("costs must be a finite positive scalar or one value per candidate")
    return costs


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _joint_likelihoods(
    probabilities: np.ndarray,
    candidate_indices: tuple[int, ...],
) -> NDArray[np.float64]:
    """Build P(y_batch | H) in candidate order under conditional independence."""
    by_hypothesis: list[NDArray[np.float64]] = []
    for hypothesis_index in range(probabilities.shape[0]):
        joint: NDArray[np.float64] = np.ones(1, dtype=float)
        for candidate_index in candidate_indices:
            joint = np.multiply.outer(
                joint,
                probabilities[hypothesis_index, candidate_index],
            ).reshape(-1)
        if not np.all(np.isfinite(joint)):
            raise ValueError("joint categorical likelihood contains non-finite values")
        total = float(joint.sum())
        if not np.isfinite(total) or not np.isclose(total, 1.0, rtol=1e-9, atol=1e-12):
            raise ValueError("joint categorical likelihood failed probability normalisation")
        by_hypothesis.append(joint)
    return np.stack(by_hypothesis, axis=0)


def _best_pair(
    conditional: np.ndarray,
    hypothesis_ids: tuple[str, ...],
    prior: np.ndarray,
) -> tuple[tuple[str, str] | None, float]:
    active = [index for index, probability in enumerate(prior) if probability > 0.0]
    best_pair: tuple[str, str] | None = None
    best_separation = 0.0
    for left, right in combinations(active, 2):
        separation = 0.5 * float(np.abs(conditional[left] - conditional[right]).sum())
        if not np.isfinite(separation):
            raise ValueError("joint pair-separation diagnostic is non-finite")
        if separation > best_separation:
            best_separation = separation
            best_pair = (hypothesis_ids[left], hypothesis_ids[right])
    return best_pair, best_separation


def design_categorical_batches(
    predictive_probabilities: Sequence[Sequence[Sequence[float]]] | np.ndarray,
    candidate_points: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    priors: Sequence[float],
    batch_size: int,
    candidate_ids: Sequence[str] | None = None,
    hypothesis_ids: Sequence[str] | None = None,
    costs: Sequence[float] | float | None = None,
    feasible: Sequence[bool] | None = None,
    cost_budget: float | None = None,
    min_distance: float = 0.0,
    minimum_information_gain_nats: float = 1e-12,
    maximum_batch_combinations: int = 10_000,
    maximum_joint_outcomes: int = 65_536,
) -> CategoricalBatchDesignResult:
    """Select one batch by exact mutual information of its joint outcome.

    predictive_probabilities has shape (H, A, O): H hypotheses, A candidate
    experiments and O outcomes per experiment. The batch likelihood is the
    product of its per-experiment likelihoods conditional on H. Ranking
    utility is joint EIG divided by total relative batch cost.

    All combinations within the declared caps are evaluated. If the
    combinatorial or joint-outcome cap would be exceeded, the function raises
    rather than truncating the search or silently changing the optimisation
    problem. min_distance applies pairwise to supplied candidate coordinates.
    This method is proposal-only and does not adjudicate truth.
    """
    probabilities: NDArray[np.float64] = np.asarray(predictive_probabilities, dtype=float)
    if (
        probabilities.ndim != 3
        or probabilities.shape[0] < 2
        or probabilities.shape[1] < 1
        or probabilities.shape[2] < 2
    ):
        raise ValueError("predictive_probabilities must have shape (H >= 2, A >= 1, O >= 2)")
    hypothesis_count, candidate_count, outcome_count = probabilities.shape
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError("predictive probabilities must be finite and non-negative")
    if not np.allclose(probabilities.sum(axis=2), 1.0, rtol=1e-9, atol=1e-12):
        raise ValueError("each hypothesis/candidate outcome distribution must sum to one")

    prior = _normalise_prior(priors, hypothesis_count)
    hids = _labels(hypothesis_ids, hypothesis_count, "hypothesis", "hypothesis_ids")
    cids = _labels(candidate_ids, candidate_count, "experiment", "candidate_ids")

    points: NDArray[np.float64] = np.asarray(candidate_points, dtype=float)
    if points.ndim == 1:
        points = points.reshape(-1, 1)
    if points.ndim != 2 or points.shape[0] != candidate_count or points.shape[1] < 1:
        raise ValueError("candidate_points must have shape (A,) or (A, D)")
    if not np.all(np.isfinite(points)):
        raise ValueError("candidate_points must contain only finite coordinates")

    action_costs = _positive_costs(costs, candidate_count)
    if feasible is None:
        feasibility: NDArray[np.bool_] = np.ones(candidate_count, dtype=bool)
    else:
        # Validate the caller's original dtype before converting: casting first
        # would silently accept integer masks such as [0, 1] as booleans.
        raw_feasibility = np.asarray(feasible)
        if raw_feasibility.shape != (candidate_count,) or raw_feasibility.dtype.kind != "b":
            raise ValueError("feasible must contain one boolean per candidate")
        feasibility = raw_feasibility.astype(bool, copy=True)

    size = _positive_integer(batch_size, "batch_size")
    combination_cap = _positive_integer(maximum_batch_combinations, "maximum_batch_combinations")
    outcome_cap = _positive_integer(maximum_joint_outcomes, "maximum_joint_outcomes")
    if not np.isfinite(min_distance) or min_distance < 0.0:
        raise ValueError("min_distance must be finite and non-negative")
    if not np.isfinite(minimum_information_gain_nats) or minimum_information_gain_nats < 0.0:
        raise ValueError("minimum_information_gain_nats must be finite and non-negative")
    if cost_budget is not None and (
        isinstance(cost_budget, (bool, np.bool_))
        or not np.isfinite(cost_budget)
        or cost_budget < 0.0
    ):
        raise ValueError("cost_budget must be finite and non-negative")

    eligible = tuple(int(index) for index in np.flatnonzero(feasibility))
    if len(eligible) < size:
        return CategoricalBatchDesignResult(
            status="ABSTAIN_NO_FEASIBLE_BATCH",
            hypothesis_ids=hids,
            prior_probabilities=tuple(float(value) for value in prior),
            selected=None,
            ranked_options=(),
            batch_size=size,
            feasible_candidate_count=len(eligible),
            evaluated_batch_count=0,
            minimum_information_gain_nats=float(minimum_information_gain_nats),
        )

    combination_count = math.comb(len(eligible), size)
    if combination_count > combination_cap:
        raise ValueError(
            f"batch search requires {combination_count} combinations; "
            f"maximum_batch_combinations is {combination_cap}"
        )
    joint_outcome_count = outcome_count**size
    if joint_outcome_count > outcome_cap:
        raise ValueError(
            f"batch has {joint_outcome_count} joint outcomes; "
            f"maximum_joint_outcomes is {outcome_cap}"
        )

    ranked: list[CategoricalBatchOption] = []
    evaluated = 0
    for candidate_indices in combinations(eligible, size):
        total_cost = math.fsum(float(action_costs[index]) for index in candidate_indices)
        if not np.isfinite(total_cost):
            raise ValueError("total batch cost is non-finite")
        if cost_budget is not None and total_cost > float(cost_budget):
            continue

        if min_distance > 0.0:
            too_close = any(
                float(np.linalg.norm(points[left] - points[right])) < min_distance
                for left, right in combinations(candidate_indices, 2)
            )
            if too_close:
                continue

        conditional = _joint_likelihoods(probabilities, candidate_indices)
        evaluated += 1
        information_gain = categorical_expected_information_gain_nats(conditional, prior.tolist())
        if not np.isfinite(information_gain):
            raise ValueError("joint expected information gain is non-finite")
        if information_gain <= minimum_information_gain_nats:
            continue

        pair, separation = _best_pair(conditional, hids, prior)
        ranked.append(
            CategoricalBatchOption(
                candidate_indices=tuple(candidate_indices),
                candidate_ids=tuple(cids[index] for index in candidate_indices),
                points=tuple(
                    tuple(float(value) for value in points[index])
                    for index in candidate_indices
                ),
                expected_information_gain_nats=float(information_gain),
                total_cost=total_cost,
                utility_nats_per_cost=float(information_gain / total_cost),
                joint_outcome_count=joint_outcome_count,
                most_discriminable_pair=pair,
                total_variation_separation=separation,
            )
        )

    ranked.sort(
        key=lambda option: (
            -option.utility_nats_per_cost,
            -option.expected_information_gain_nats,
            option.candidate_ids,
            option.candidate_indices,
        )
    )
    selected = ranked[0] if ranked else None
    if selected is not None:
        status = "PROPOSED"
    elif evaluated == 0:
        status = "ABSTAIN_NO_FEASIBLE_BATCH"
    else:
        status = "ABSTAIN_NO_DISCRIMINATING_BATCH"

    return CategoricalBatchDesignResult(
        status=status,
        hypothesis_ids=hids,
        prior_probabilities=tuple(float(value) for value in prior),
        selected=selected,
        ranked_options=tuple(ranked),
        batch_size=size,
        feasible_candidate_count=len(eligible),
        evaluated_batch_count=evaluated,
        minimum_information_gain_nats=float(minimum_information_gain_nats),
    )


def update_categorical_batch_hypothesis_posterior(
    priors: Sequence[float],
    predictive_probabilities: Sequence[Sequence[Sequence[float]]] | np.ndarray,
    candidate_indices: Sequence[int],
    observed_outcomes: Sequence[int],
    *,
    hypothesis_ids: Sequence[str] | None = None,
    candidate_ids: Sequence[str] | None = None,
) -> CategoricalBatchHypothesisPosterior:
    """Update model weights from actual outcomes of a categorical batch.

    The joint likelihood is evaluated in log space under the same conditional-
    independence assumption as the batch selector. Impossible observations
    fail closed; no posterior is fabricated.
    """
    probabilities = np.asarray(predictive_probabilities, dtype=float)
    if (
        probabilities.ndim != 3
        or probabilities.shape[0] < 2
        or probabilities.shape[1] < 1
        or probabilities.shape[2] < 2
    ):
        raise ValueError("predictive_probabilities must have shape (H >= 2, A >= 1, O >= 2)")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError("predictive probabilities must be finite and non-negative")
    if not np.allclose(probabilities.sum(axis=2), 1.0, rtol=1e-9, atol=1e-12):
        raise ValueError("each hypothesis/candidate outcome distribution must sum to one")

    hypothesis_count, candidate_count, outcome_count = probabilities.shape
    prior = _normalise_prior(priors, hypothesis_count)
    hids = _labels(hypothesis_ids, hypothesis_count, "hypothesis", "hypothesis_ids")
    cids = _labels(candidate_ids, candidate_count, "experiment", "candidate_ids")

    indices = tuple(candidate_indices)
    outcomes = tuple(observed_outcomes)
    if not indices or len(indices) != len(outcomes):
        raise ValueError("candidate_indices and observed_outcomes must have the same non-zero length")
    normalised_indices: list[int] = []
    seen: set[int] = set()
    for value in indices:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("candidate_indices must contain integer indices")
        index = int(value)
        if index < 0 or index >= candidate_count:
            raise ValueError("candidate index is outside the available range")
        if index in seen:
            raise ValueError("candidate_indices must not contain duplicates")
        seen.add(index)
        normalised_indices.append(index)

    normalised_outcomes: list[int] = []
    for value in outcomes:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("observed_outcomes must contain integer outcome indices")
        outcome = int(value)
        if outcome < 0 or outcome >= outcome_count:
            raise ValueError("observed outcome is outside the available range")
        normalised_outcomes.append(outcome)

    log_joint = np.full(hypothesis_count, -np.inf, dtype=float)
    positive_prior = prior > 0.0
    log_joint[positive_prior] = np.log(prior[positive_prior])
    for index, outcome in zip(normalised_indices, normalised_outcomes, strict=True):
        likelihood = probabilities[:, index, outcome]
        positive_likelihood = likelihood > 0.0
        log_joint[~positive_likelihood] = -np.inf
        active = positive_likelihood & np.isfinite(log_joint)
        log_joint[active] += np.log(likelihood[active])

    maximum = float(np.max(log_joint))
    if not np.isfinite(maximum):
        raise ValueError("observed batch has zero probability under every positive-prior hypothesis")
    log_evidence = maximum + math.log(float(np.exp(log_joint - maximum).sum()))
    posterior = np.exp(log_joint - log_evidence)
    if not np.all(np.isfinite(posterior)):
        raise ValueError("batch posterior contains non-finite probabilities")
    posterior_total = float(posterior.sum())
    if not np.isfinite(posterior_total) or posterior_total <= 0.0:
        raise ValueError("batch posterior has no finite probability mass")
    posterior /= posterior_total

    selected_ids = tuple(cids[index] for index in normalised_indices)
    return CategoricalBatchHypothesisPosterior(
        hypothesis_ids=hids,
        probabilities=tuple(float(value) for value in posterior),
        candidate_ids=selected_ids,
        observed_outcomes=tuple(normalised_outcomes),
        log_evidence=float(log_evidence),
    )
