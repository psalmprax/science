"""Domain-agnostic, multi-hypothesis experiment design by expected information gain.

This module proposes measurements only. It does not adjudicate hypotheses, inspect
confirmation holdouts, or promote scientific claims.

Status: experimental.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import cast

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ExperimentOption:
    """One proposed experiment and its model-discrimination diagnostics."""

    candidate_index: int
    candidate_id: str
    point: tuple[float, ...]
    expected_information_gain_nats: float
    utility_nats_per_cost: float
    expected_observation_std: float
    most_discriminable_pair: tuple[str, str] | None
    pair_separation: float


@dataclass(frozen=True)
class DiscriminatingDesignResult:
    """Immutable proposal record; selected options are not evidence of truth."""

    status: str
    hypothesis_ids: tuple[str, ...]
    prior_probabilities: tuple[float, ...]
    selected: tuple[ExperimentOption, ...]
    ranked_options: tuple[ExperimentOption, ...]
    requested_count: int
    feasible_candidate_count: int
    quadrature_order: int
    minimum_information_gain_nats: float
    selection_method: str = "greedy_marginal_gaussian_eig_with_geometric_diversity"


@dataclass(frozen=True)
class HypothesisPosterior:
    """Posterior model weights after one observed measurement."""

    hypothesis_ids: tuple[str, ...]
    probabilities: tuple[float, ...]
    observed_value: float
    log_evidence: float


def _probabilities(values: Sequence[float], size: int) -> NDArray[np.float64]:
    prior: NDArray[np.float64] = np.asarray(values, dtype=float)
    if prior.shape != (size,) or not np.all(np.isfinite(prior)):
        raise ValueError("priors must be a finite vector with one value per hypothesis")
    if np.any(prior < 0.0) or not np.any(prior > 0.0):
        raise ValueError("priors must be non-negative with positive total mass")
    total = float(prior.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("priors must have a finite positive sum")
    return prior / total


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    safe_maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    total = np.sum(np.exp(values - safe_maximum), axis=axis, keepdims=True)
    result: NDArray[np.float64] = safe_maximum + np.log(np.maximum(total, np.finfo(float).tiny))
    result = np.where(np.isfinite(maximum), result, -np.inf)
    return cast(NDArray[np.float64], np.squeeze(result, axis=axis))


def _gaussian_eig_nats(
    means: np.ndarray,
    predictive_stds: np.ndarray,
    prior: np.ndarray,
    measurement_noise_std: float,
    quadrature_order: int,
) -> float:
    """Compute I(H;Y) for a Gaussian mixture using deterministic Gauss-Hermite quadrature."""
    observation_stds = np.sqrt(predictive_stds**2 + measurement_noise_std**2)
    if np.count_nonzero(prior) <= 1:
        return 0.0

    nodes, weights = np.polynomial.hermite.hermgauss(quadrature_order)
    log_prior = np.full(prior.shape, -np.inf, dtype=float)
    active = prior > 0.0
    log_prior[active] = np.log(prior[active])
    log_normalizer = 0.5 * np.log(2.0 * np.pi)

    conditional_entropies: NDArray[np.float64] = np.zeros(len(prior), dtype=float)
    for source_index, (mean, std) in enumerate(zip(means, observation_stds, strict=True)):
        samples = mean + np.sqrt(2.0) * std * nodes
        residual = (samples[None, :] - means[:, None]) / observation_stds[:, None]
        log_likelihood = (
            -0.5 * residual**2
            - np.log(observation_stds)[:, None]
            - log_normalizer
        )
        log_mixture = _logsumexp(log_prior[:, None] + log_likelihood, axis=0)
        log_source = log_likelihood[source_index]
        conditional_entropies[source_index] = float(
            np.sum((weights / np.sqrt(np.pi)) * (log_source - log_mixture))
        )

    information = float(np.dot(prior, conditional_entropies))
    if not np.isfinite(information):
        raise ValueError("Gaussian EIG quadrature produced a non-finite result; rescale inputs")
    # Mutual information is non-negative; quadrature round-off may produce a
    # tiny negative value when the hypotheses make indistinguishable predictions.
    return max(0.0, information)


def _most_discriminable_pair(
    means: np.ndarray,
    observation_stds: np.ndarray,
    hypothesis_ids: tuple[str, ...],
    prior: np.ndarray,
) -> tuple[tuple[str, str] | None, float]:
    active = [index for index, probability in enumerate(prior) if probability > 0.0]
    if len(active) < 2:
        return None, 0.0
    best_pair: tuple[str, str] | None = None
    best_separation = -1.0
    for left, right in combinations(active, 2):
        denominator = float(np.hypot(observation_stds[left], observation_stds[right]))
        separation = abs(float(means[left] - means[right])) / denominator
        pair = (hypothesis_ids[left], hypothesis_ids[right])
        if separation > best_separation:
            best_separation = separation
            best_pair = pair
    return best_pair, max(0.0, best_separation)


def _expand_action_vector(
    values: Sequence[float] | float,
    action_count: int,
    name: str,
    *,
    strictly_positive: bool,
) -> NDArray[np.float64]:
    array: NDArray[np.float64] = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = np.full(action_count, float(array))
    else:
        array = array.reshape(-1)
    if array.shape != (action_count,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite scalar or one value per candidate")
    if strictly_positive and np.any(array <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    if not strictly_positive and np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return array


def design_discriminating_experiments(
    predictive_means: Sequence[Sequence[float]] | np.ndarray,
    predictive_stds: Sequence[Sequence[float]] | np.ndarray,
    candidate_points: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    priors: Sequence[float],
    measurement_noise_std: Sequence[float] | float,
    candidate_ids: Sequence[str] | None = None,
    hypothesis_ids: Sequence[str] | None = None,
    costs: Sequence[float] | float | None = None,
    feasible: Sequence[bool] | None = None,
    n_select: int = 1,
    min_distance: float = 0.0,
    quadrature_order: int = 32,
    minimum_information_gain_nats: float = 1e-12,
) -> DiscriminatingDesignResult:
    """Select experiments expected to distinguish competing predictive hypotheses.

    Predictive standard deviations describe uncertainty under each hypothesis;
    measurement noise describes the observation process. Their variances are
    added before computing the mutual information I(H;Y | experiment).

    A returned multi-point batch is greedy marginal EIG with a geometric
    diversity constraint, not a joint-batch mutual-information optimisation.
    This function proposes measurements only; it never adjudicates truth.
    """
    means: NDArray[np.float64] = np.asarray(predictive_means, dtype=float)
    if means.ndim != 2 or means.shape[0] < 2 or means.shape[1] < 1:
        raise ValueError("predictive_means must have shape (H >= 2, A >= 1)")
    hypothesis_count, action_count = means.shape
    if not np.all(np.isfinite(means)):
        raise ValueError("predictive_means must contain only finite values")

    stds: NDArray[np.float64] = np.asarray(predictive_stds, dtype=float)
    try:
        stds = np.broadcast_to(stds, means.shape)
    except ValueError as exc:
        raise ValueError("predictive_stds must be broadcastable to H x A") from exc
    if not np.all(np.isfinite(stds)) or np.any(stds < 0.0):
        raise ValueError("predictive_stds must be finite and non-negative")

    points: NDArray[np.float64] = np.asarray(candidate_points, dtype=float)
    if points.ndim == 1:
        points = points.reshape(-1, 1)
    if points.ndim != 2 or points.shape[0] != action_count or points.shape[1] < 1:
        raise ValueError("candidate_points must have shape (A,) or (A, D)")
    if not np.all(np.isfinite(points)):
        raise ValueError("candidate_points must contain only finite coordinates")

    prior = _probabilities(priors, hypothesis_count)
    noise = _expand_action_vector(
        measurement_noise_std,
        action_count,
        "measurement_noise_std",
        strictly_positive=True,
    )
    action_costs = (
        np.ones(action_count, dtype=float)
        if costs is None
        else _expand_action_vector(costs, action_count, "costs", strictly_positive=True)
    )
    if feasible is None:
        feasibility: NDArray[np.bool_] = np.ones(action_count, dtype=bool)
    else:
        raw_feasibility: NDArray[np.bool_] = np.asarray(feasible, dtype=bool)
        if raw_feasibility.shape != (action_count,) or raw_feasibility.dtype.kind != "b":
            raise ValueError("feasible must contain one boolean per candidate")
        feasibility = raw_feasibility

    if candidate_ids is None:
        ids = tuple(f"experiment_{index}" for index in range(action_count))
    else:
        ids = tuple(str(value) for value in candidate_ids)
        if len(ids) != action_count or any(not value.strip() for value in ids):
            raise ValueError("candidate_ids must contain one non-empty label per candidate")
        if len(set(ids)) != len(ids):
            raise ValueError("candidate_ids must be unique")

    if hypothesis_ids is None:
        hids = tuple(f"hypothesis_{index}" for index in range(hypothesis_count))
    else:
        hids = tuple(str(value) for value in hypothesis_ids)
        if len(hids) != hypothesis_count or any(not value.strip() for value in hids):
            raise ValueError("hypothesis_ids must contain one non-empty label per hypothesis")
        if len(set(hids)) != len(hids):
            raise ValueError("hypothesis_ids must be unique")

    if isinstance(n_select, bool) or not isinstance(n_select, int) or n_select < 1:
        raise ValueError("n_select must be a positive integer")
    if (
        isinstance(quadrature_order, bool)
        or not isinstance(quadrature_order, int)
        or not 8 <= quadrature_order <= 128
    ):
        raise ValueError("quadrature_order must be an integer between 8 and 128")
    if not np.isfinite(min_distance) or min_distance < 0.0:
        raise ValueError("min_distance must be finite and non-negative")
    if (
        not np.isfinite(minimum_information_gain_nats)
        or minimum_information_gain_nats < 0.0
    ):
        raise ValueError("minimum_information_gain_nats must be finite and non-negative")

    ranked: list[ExperimentOption] = []
    for action_index in range(action_count):
        if not feasibility[action_index]:
            continue
        active_indices = np.flatnonzero(prior > 0.0)
        active_prior = prior[active_indices]
        action_means = means[active_indices, action_index]
        action_predictive_stds = stds[active_indices, action_index]
        action_stds = np.sqrt(action_predictive_stds**2 + noise[action_index] ** 2)
        eig = _gaussian_eig_nats(
            action_means,
            action_predictive_stds,
            active_prior,
            float(noise[action_index]),
            quadrature_order,
        )
        if eig <= minimum_information_gain_nats:
            continue
        mixture_mean = float(np.dot(active_prior, action_means))
        mixture_variance = float(
            np.dot(
                active_prior,
                action_stds**2 + (action_means - mixture_mean) ** 2,
            )
        )
        if not np.isfinite(mixture_variance):
            raise ValueError("predictive mixture variance is non-finite; rescale model outputs")
        active_hypothesis_ids = tuple(hids[index] for index in active_indices)
        pair, separation = _most_discriminable_pair(
            action_means, action_stds, active_hypothesis_ids, active_prior
        )
        if not np.isfinite(separation):
            raise ValueError("hypothesis separation is non-finite; rescale model outputs")
        ranked.append(
            ExperimentOption(
                candidate_index=action_index,
                candidate_id=ids[action_index],
                point=tuple(float(value) for value in points[action_index]),
                expected_information_gain_nats=eig,
                utility_nats_per_cost=eig / float(action_costs[action_index]),
                expected_observation_std=float(np.sqrt(mixture_variance)),
                most_discriminable_pair=pair,
                pair_separation=separation,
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
    selected: list[ExperimentOption] = []
    for option in ranked:
        candidate_point = points[option.candidate_index]
        if all(
            float(np.linalg.norm(candidate_point - points[chosen.candidate_index]))
            >= min_distance
            for chosen in selected
        ):
            selected.append(option)
            if len(selected) == n_select:
                break

    return DiscriminatingDesignResult(
        status="PROPOSED" if selected else "ABSTAIN_NO_DISCRIMINATING_EXPERIMENT",
        hypothesis_ids=hids,
        prior_probabilities=tuple(float(value) for value in prior),
        selected=tuple(selected),
        ranked_options=tuple(ranked),
        requested_count=n_select,
        feasible_candidate_count=int(feasibility.sum()),
        quadrature_order=quadrature_order,
        minimum_information_gain_nats=float(minimum_information_gain_nats),
    )


def update_hypothesis_posterior(
    priors: Sequence[float],
    predictive_means: Sequence[float],
    predictive_stds: Sequence[float],
    *,
    measurement_noise_std: float,
    observed_value: float,
    hypothesis_ids: Sequence[str] | None = None,
) -> HypothesisPosterior:
    """Bayesian model-weight update after one scalar Gaussian observation.

    Predictive and measurement variances are added. This updates model weights
    only; it does not prove a model correct or replace the repository referee.
    """
    means: NDArray[np.float64] = np.asarray(predictive_means, dtype=float)
    stds: NDArray[np.float64] = np.asarray(predictive_stds, dtype=float)
    if means.ndim != 1 or means.size < 2 or stds.shape != means.shape:
        raise ValueError("predictive_means and predictive_stds must be matching 1-D vectors")
    if (
        not np.all(np.isfinite(means))
        or not np.all(np.isfinite(stds))
        or np.any(stds < 0.0)
    ):
        raise ValueError("predictive means must be finite and predictive stds non-negative")
    if not np.isfinite(measurement_noise_std) or measurement_noise_std <= 0.0:
        raise ValueError("measurement_noise_std must be finite and positive")
    if not np.isfinite(observed_value):
        raise ValueError("observed_value must be finite")

    prior = _probabilities(priors, len(means))
    if hypothesis_ids is None:
        hids = tuple(f"hypothesis_{index}" for index in range(len(means)))
    else:
        hids = tuple(str(value) for value in hypothesis_ids)
        if len(hids) != len(means) or any(not value.strip() for value in hids):
            raise ValueError("hypothesis_ids must contain one non-empty label per hypothesis")
        if len(set(hids)) != len(hids):
            raise ValueError("hypothesis_ids must be unique")

    observation_stds = np.sqrt(stds**2 + float(measurement_noise_std) ** 2)
    residual = (float(observed_value) - means) / observation_stds
    log_likelihood = (
        -0.5 * residual**2
        - np.log(observation_stds)
        - 0.5 * np.log(2.0 * np.pi)
    )
    log_prior = np.full(prior.shape, -np.inf, dtype=float)
    active = prior > 0.0
    log_prior[active] = np.log(prior[active])
    log_joint = log_prior + log_likelihood
    log_evidence = float(_logsumexp(log_joint, axis=0))
    if not np.isfinite(log_evidence):
        raise ValueError(
            "observation is numerically impossible under the supplied predictive distributions"
        )
    posterior = np.exp(log_joint - log_evidence)
    posterior /= posterior.sum()
    return HypothesisPosterior(
        hypothesis_ids=hids,
        probabilities=tuple(float(value) for value in posterior),
        observed_value=float(observed_value),
        log_evidence=log_evidence,
    )
