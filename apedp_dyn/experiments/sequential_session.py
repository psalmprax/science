"""Sequential experiment sessions for Gaussian and categorical hypotheses.

A session proposes one experiment, waits for an actual observation, updates
hypothesis probabilities, consumes that experiment, and enforces fixed budgets.
It is an orchestration layer for proposers only; it is not a scientific referee.

Status: experimental.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .categorical_design import (
    CategoricalDesignResult,
    design_categorical_experiments,
    update_categorical_hypothesis_posterior,
)
from .discriminating_design import (
    DiscriminatingDesignResult,
    design_discriminating_experiments,
    update_hypothesis_posterior,
)


@dataclass(frozen=True)
class SequentialObservation:
    """Append-only in-memory record of an executed experiment and its update."""

    candidate_id: str
    observed_value: float | str
    cost: float
    prior_probabilities: tuple[float, ...]
    posterior_probabilities: tuple[float, ...]
    log_evidence: float


def _validate_session_controls(
    max_experiments: int | None,
    cost_budget: float | None,
) -> None:
    if max_experiments is not None and (
        isinstance(max_experiments, bool)
        or not isinstance(max_experiments, int)
        or max_experiments < 1
    ):
        raise ValueError("max_experiments must be a positive integer or None")
    if cost_budget is not None and (
        isinstance(cost_budget, bool)
        or not np.isfinite(cost_budget)
        or cost_budget < 0.0
    ):
        raise ValueError("cost_budget must be finite and non-negative")


def _make_labels(values: Sequence[str] | None, count: int, prefix: str, name: str) -> tuple[str, ...]:
    if values is None:
        return tuple(f"{prefix}_{index}" for index in range(count))
    labels = tuple(str(value) for value in values)
    if len(labels) != count or any(not value.strip() for value in labels):
        raise ValueError(f"{name} must contain one non-empty label per item")
    if len(set(labels)) != len(labels):
        raise ValueError(f"{name} must be unique")
    return labels


def _prepare_controls(
    candidate_count: int,
    candidate_ids: Sequence[str] | None,
    costs: Sequence[float] | float | None,
    feasible: Sequence[bool] | None,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    ids = _make_labels(candidate_ids, candidate_count, "experiment", "candidate_ids")
    action_costs: NDArray[np.float64]
    if costs is None:
        action_costs = np.ones(candidate_count, dtype=float)
    else:
        raw: NDArray[np.float64] = np.asarray(costs, dtype=float)
        action_costs = (
            np.full(candidate_count, float(raw))
            if raw.ndim == 0
            else raw.reshape(-1)
        )
        if (
            action_costs.shape != (candidate_count,)
            or not np.all(np.isfinite(action_costs))
            or np.any(action_costs <= 0.0)
        ):
            raise ValueError("costs must be a finite positive scalar or one value per candidate")
    feasibility: NDArray[np.bool_]
    if feasible is None:
        feasibility = np.ones(candidate_count, dtype=bool)
    else:
        raw_feasibility: NDArray[np.bool_] = np.asarray(feasible, dtype=bool)
        if raw_feasibility.shape != (candidate_count,) or raw_feasibility.dtype.kind != "b":
            raise ValueError("feasible must contain one boolean per candidate")
        feasibility = raw_feasibility.copy()
    return ids, action_costs, feasibility


class GaussianDiscriminationSession:
    """Closed-loop model-discrimination session for scalar Gaussian observations.

    Predictive distributions are fixed for the session. Each actual observation
    updates model probabilities, after which the next action is selected from
    the unconsumed candidates. Use a new session or domain adapter when parameter
    learning changes the hypotheses' predictive distributions.
    """

    def __init__(
        self,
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
        max_experiments: int | None = None,
        cost_budget: float | None = None,
        quadrature_order: int = 32,
        minimum_information_gain_nats: float = 1e-12,
    ) -> None:
        means: NDArray[np.float64] = np.asarray(predictive_means, dtype=float)
        if means.ndim != 2 or means.shape[0] < 2 or means.shape[1] < 1:
            raise ValueError("predictive_means must have shape (H >= 2, A >= 1)")
        if not np.all(np.isfinite(means)):
            raise ValueError("predictive_means must be finite")
        stds: NDArray[np.float64] = np.asarray(predictive_stds, dtype=float)
        try:
            stds = np.broadcast_to(stds, means.shape).copy()
        except ValueError as exc:
            raise ValueError("predictive_stds must be broadcastable to H x A") from exc
        if not np.all(np.isfinite(stds)) or np.any(stds < 0.0):
            raise ValueError("predictive_stds must be finite and non-negative")
        points: NDArray[np.float64] = np.asarray(candidate_points, dtype=float)
        if points.ndim == 1:
            points = points.reshape(-1, 1)
        if (
            points.ndim != 2
            or points.shape[0] != means.shape[1]
            or points.shape[1] < 1
            or not np.all(np.isfinite(points))
        ):
            raise ValueError("candidate_points must be finite with shape (A,) or (A, D)")

        hypotheses = _make_labels(hypothesis_ids, means.shape[0], "hypothesis", "hypothesis_ids")
        ids, action_costs, feasibility = _prepare_controls(
            means.shape[1], candidate_ids, costs, feasible
        )
        _validate_session_controls(max_experiments, cost_budget)

        # Let the public calculator validate priors, noise, quadrature and the
        # minimum EIG threshold without making any candidate selectable.
        design_discriminating_experiments(
            means,
            stds,
            points,
            priors=priors,
            measurement_noise_std=measurement_noise_std,
            candidate_ids=ids,
            hypothesis_ids=hypotheses,
            costs=action_costs.tolist(),
            feasible=np.zeros(means.shape[1], dtype=bool).tolist(),
            quadrature_order=quadrature_order,
            minimum_information_gain_nats=minimum_information_gain_nats,
        )

        self._means = means.copy()
        self._stds = stds
        self._points: NDArray[np.float64] = points.copy()
        self._hypothesis_ids = hypotheses
        self._candidate_ids = ids
        self._costs = action_costs
        self._feasible = feasibility
        self._priors: NDArray[np.float64] = np.asarray(priors, dtype=float)
        self._priors = self._priors / self._priors.sum()
        self._noise: NDArray[np.float64] = np.asarray(measurement_noise_std, dtype=float)
        self._noise = (
            np.full(means.shape[1], float(self._noise))
            if self._noise.ndim == 0
            else self._noise.reshape(-1)
        )
        self._remaining = list(range(means.shape[1]))
        self._max_experiments = max_experiments
        self._cost_budget = cost_budget
        self._remaining_cost = cost_budget
        self._quadrature_order = quadrature_order
        self._minimum_eig = minimum_information_gain_nats
        self._pending_index: int | None = None
        self._history: list[SequentialObservation] = []
        self._termination_reason: str | None = None

    @property
    def posterior_probabilities(self) -> tuple[float, ...]:
        return tuple(float(value) for value in self._priors)

    @property
    def history(self) -> tuple[SequentialObservation, ...]:
        return tuple(self._history)

    @property
    def pending_candidate_id(self) -> str | None:
        if self._pending_index is None:
            return None
        return self._candidate_ids[self._pending_index]

    @property
    def remaining_candidate_ids(self) -> tuple[str, ...]:
        return tuple(self._candidate_ids[index] for index in self._remaining)

    @property
    def remaining_cost_budget(self) -> float | None:
        return self._remaining_cost

    @property
    def termination_reason(self) -> str | None:
        return self._termination_reason

    def propose(self) -> DiscriminatingDesignResult | None:
        """Propose one next experiment, or return None when the session is finished."""
        if self._pending_index is not None:
            raise RuntimeError("the pending experiment must be observed before proposing another")
        if self._termination_reason is not None:
            return None
        if self._max_experiments is not None and len(self._history) >= self._max_experiments:
            self._termination_reason = "MAX_EXPERIMENTS_REACHED"
            return None

        eligible = [
            index for index in self._remaining
            if self._feasible[index]
            and (self._remaining_cost is None or self._costs[index] <= self._remaining_cost)
        ]
        if not eligible:
            self._termination_reason = "NO_FEASIBLE_CANDIDATE_WITHIN_BUDGET"
            return None

        result = design_discriminating_experiments(
            self._means[:, eligible],
            self._stds[:, eligible],
            self._points[eligible],
            priors=self._priors.tolist(),
            measurement_noise_std=self._noise[eligible].tolist(),
            candidate_ids=[self._candidate_ids[index] for index in eligible],
            hypothesis_ids=self._hypothesis_ids,
            costs=self._costs[eligible].tolist(),
            feasible=[True] * len(eligible),
            n_select=1,
            quadrature_order=self._quadrature_order,
            minimum_information_gain_nats=self._minimum_eig,
        )
        if not result.selected:
            self._termination_reason = "NO_DISCRIMINATING_EXPERIMENT"
            return result
        local_index = result.selected[0].candidate_index
        self._pending_index = eligible[local_index]
        return result

    def observe(self, candidate_id: str, observed_value: float) -> tuple[float, ...]:
        """Record an actual finite scalar observation and update model probabilities."""
        if self._pending_index is None:
            raise RuntimeError("no experiment is pending")
        index = self._pending_index
        if candidate_id != self._candidate_ids[index]:
            raise ValueError("candidate_id does not match the pending experiment")

        posterior = update_hypothesis_posterior(
            self._priors.tolist(),
            self._means[:, index].tolist(),
            self._stds[:, index].tolist(),
            measurement_noise_std=float(self._noise[index]),
            observed_value=observed_value,
            hypothesis_ids=self._hypothesis_ids,
        )
        before = tuple(float(value) for value in self._priors)
        cost = float(self._costs[index])
        event = SequentialObservation(
            candidate_id=self._candidate_ids[index],
            observed_value=float(observed_value),
            cost=cost,
            prior_probabilities=before,
            posterior_probabilities=posterior.probabilities,
            log_evidence=posterior.log_evidence,
        )
        # Mutate state only after the actual observation has a valid posterior.
        self._priors = np.asarray(posterior.probabilities, dtype=float)
        self._remaining.remove(index)
        if self._remaining_cost is not None:
            self._remaining_cost = max(0.0, self._remaining_cost - cost)
        self._history.append(event)
        self._pending_index = None
        return posterior.probabilities


class CategoricalDiscriminationSession:
    """Closed-loop model-discrimination session for finite categorical outcomes."""

    def __init__(
        self,
        predictive_probabilities: Sequence[Sequence[Sequence[float]]] | np.ndarray,
        candidate_points: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        *,
        priors: Sequence[float],
        candidate_ids: Sequence[str] | None = None,
        hypothesis_ids: Sequence[str] | None = None,
        outcome_ids: Sequence[str] | None = None,
        costs: Sequence[float] | float | None = None,
        feasible: Sequence[bool] | None = None,
        max_experiments: int | None = None,
        cost_budget: float | None = None,
        minimum_information_gain_nats: float = 1e-12,
    ) -> None:
        probabilities: NDArray[np.float64] = np.asarray(predictive_probabilities, dtype=float)
        if (
            probabilities.ndim != 3
            or probabilities.shape[0] < 2
            or probabilities.shape[1] < 1
            or probabilities.shape[2] < 2
            or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0.0)
            or not np.allclose(probabilities.sum(axis=2), 1.0, rtol=1e-9, atol=1e-12)
        ):
            raise ValueError("predictive_probabilities must be finite, non-negative H x A x O distributions")

        hypothesis_count, candidate_count, outcome_count = probabilities.shape
        hypotheses = _make_labels(hypothesis_ids, hypothesis_count, "hypothesis", "hypothesis_ids")
        outcomes = _make_labels(outcome_ids, outcome_count, "outcome", "outcome_ids")
        ids, action_costs, feasibility = _prepare_controls(
            candidate_count, candidate_ids, costs, feasible
        )
        _validate_session_controls(max_experiments, cost_budget)

        # Reuse the public selector as the source of truth for prior and control
        # validation; with no feasible actions it cannot emit a proposal.
        design_categorical_experiments(
            probabilities,
            np.asarray(candidate_points, dtype=float),
            priors=priors,
            candidate_ids=ids,
            hypothesis_ids=hypotheses,
            outcome_ids=outcomes,
            costs=action_costs.tolist(),
            feasible=np.zeros(candidate_count, dtype=bool).tolist(),
            minimum_information_gain_nats=minimum_information_gain_nats,
        )
        points: NDArray[np.float64] = np.asarray(candidate_points, dtype=float)
        if points.ndim == 1:
            points = points.reshape(-1, 1)
        self._probabilities: NDArray[np.float64] = probabilities.copy()
        self._points: NDArray[np.float64] = points.copy()
        self._hypothesis_ids = hypotheses
        self._outcome_ids = outcomes
        self._candidate_ids = ids
        self._costs = action_costs
        self._feasible = feasibility
        self._priors: NDArray[np.float64] = np.asarray(priors, dtype=float)
        self._priors = self._priors / self._priors.sum()
        self._remaining = list(range(candidate_count))
        self._max_experiments = max_experiments
        self._cost_budget = cost_budget
        self._remaining_cost = cost_budget
        self._minimum_eig = minimum_information_gain_nats
        self._pending_index: int | None = None
        self._history: list[SequentialObservation] = []
        self._termination_reason: str | None = None

    @property
    def posterior_probabilities(self) -> tuple[float, ...]:
        return tuple(float(value) for value in self._priors)

    @property
    def history(self) -> tuple[SequentialObservation, ...]:
        return tuple(self._history)

    @property
    def pending_candidate_id(self) -> str | None:
        if self._pending_index is None:
            return None
        return self._candidate_ids[self._pending_index]

    @property
    def remaining_candidate_ids(self) -> tuple[str, ...]:
        return tuple(self._candidate_ids[index] for index in self._remaining)

    @property
    def remaining_cost_budget(self) -> float | None:
        return self._remaining_cost

    @property
    def termination_reason(self) -> str | None:
        return self._termination_reason

    def propose(self) -> CategoricalDesignResult | None:
        """Propose one next experiment, or return None when the session is finished."""
        if self._pending_index is not None:
            raise RuntimeError("the pending experiment must be observed before proposing another")
        if self._termination_reason is not None:
            return None
        if self._max_experiments is not None and len(self._history) >= self._max_experiments:
            self._termination_reason = "MAX_EXPERIMENTS_REACHED"
            return None

        eligible = [
            index for index in self._remaining
            if self._feasible[index]
            and (self._remaining_cost is None or self._costs[index] <= self._remaining_cost)
        ]
        if not eligible:
            self._termination_reason = "NO_FEASIBLE_CANDIDATE_WITHIN_BUDGET"
            return None

        result = design_categorical_experiments(
            self._probabilities[:, eligible, :],
            self._points[eligible],
            priors=self._priors.tolist(),
            candidate_ids=[self._candidate_ids[index] for index in eligible],
            hypothesis_ids=self._hypothesis_ids,
            outcome_ids=self._outcome_ids,
            costs=self._costs[eligible].tolist(),
            feasible=[True] * len(eligible),
            n_select=1,
            minimum_information_gain_nats=self._minimum_eig,
        )
        if not result.selected:
            self._termination_reason = "NO_DISCRIMINATING_EXPERIMENT"
            return result
        local_index = result.selected[0].candidate_index
        self._pending_index = eligible[local_index]
        return result

    def observe(self, candidate_id: str, observed_outcome: str | int) -> tuple[float, ...]:
        """Record an actual categorical observation and update model probabilities."""
        if self._pending_index is None:
            raise RuntimeError("no experiment is pending")
        index = self._pending_index
        if candidate_id != self._candidate_ids[index]:
            raise ValueError("candidate_id does not match the pending experiment")

        posterior = update_categorical_hypothesis_posterior(
            self._priors.tolist(),
            self._probabilities[:, index, :],
            observed_outcome,
            hypothesis_ids=self._hypothesis_ids,
            outcome_ids=self._outcome_ids,
        )
        before = tuple(float(value) for value in self._priors)
        cost = float(self._costs[index])
        event = SequentialObservation(
            candidate_id=self._candidate_ids[index],
            observed_value=posterior.observed_outcome,
            cost=cost,
            prior_probabilities=before,
            posterior_probabilities=posterior.probabilities,
            log_evidence=posterior.log_evidence,
        )
        self._priors = np.asarray(posterior.probabilities, dtype=float)
        self._remaining.remove(index)
        if self._remaining_cost is not None:
            self._remaining_cost = max(0.0, self._remaining_cost - cost)
        self._history.append(event)
        self._pending_index = None
        return posterior.probabilities
