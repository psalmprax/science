"""ODE adapter for the domain-agnostic discriminating experiment designer.

The caller supplies rival ODE right-hand sides and feasible candidate states.
This adapter evaluates the rivals at those states, then delegates experiment
ranking and information calculations to the shared experiments package.

Status: experimental.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from apedp_dyn.discovery_l2 import deciding_measurement as dm
from apedp_dyn.experiments.discriminating_design import (
    DiscriminatingDesignResult,
    design_discriminating_experiments,
)


def design_ode_discriminating_measurements(
    rivals: Sequence[str | sp.Expr],
    variable_names: Sequence[str],
    candidate_states: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    measurement_noise_std: Sequence[float] | float,
    predictive_stds: Sequence[Sequence[float]] | np.ndarray | None = None,
    priors: Sequence[float] | None = None,
    candidate_ids: Sequence[str] | None = None,
    hypothesis_ids: Sequence[str] | None = None,
    costs: Sequence[float] | float | None = None,
    feasible: Sequence[bool] | None = None,
    n_select: int = 1,
    min_distance: float = 0.0,
    quadrature_order: int = 32,
    minimum_information_gain_nats: float = 1e-12,
) -> DiscriminatingDesignResult:
    """Select candidate states that distinguish supplied rival ODE components.

    The rivals are predictions for one component's derivative at each state.
    If no predictive_stds are supplied, each symbolic rival is treated as
    deterministic conditional on its expression; measurement noise remains
    separate. Supply non-zero predictive_stds when coefficient/model
    uncertainty is available. This function proposes measurement states only.
    """
    if len(rivals) < 2:
        raise ValueError("at least two rival ODE components are required")
    if not variable_names or len(set(variable_names)) != len(variable_names):
        raise ValueError("variable_names must be non-empty and unique")

    states: NDArray[np.float64] = np.asarray(candidate_states, dtype=float)
    if states.ndim == 1:
        if len(variable_names) == 1:
            states = states.reshape(-1, 1)
        elif states.size == len(variable_names):
            states = states.reshape(1, -1)
        else:
            raise ValueError("candidate_states must have one column per variable")
    if states.ndim != 2 or states.shape[1] != len(variable_names) or states.shape[0] < 1:
        raise ValueError("candidate_states must have shape (A, number_of_variables)")
    if not np.all(np.isfinite(states)):
        raise ValueError("candidate_states must contain only finite values")

    predictions: NDArray[np.float64] = np.asarray(dm.predictions(rivals, variable_names, states), dtype=float)
    expected_shape = (len(rivals), len(states))
    if predictions.shape != expected_shape:
        raise ValueError(f"rival prediction matrix must have shape {expected_shape}")
    if not np.all(np.isfinite(predictions)):
        raise ValueError("rival ODE predictions must be finite at every candidate state")

    uncertainty: NDArray[np.float64] = (
        np.zeros_like(predictions)
        if predictive_stds is None
        else np.asarray(predictive_stds, dtype=float)
    )
    if priors is None:
        model_priors: Sequence[float] = tuple(1.0 / len(rivals) for _ in rivals)
    else:
        model_priors = priors

    return design_discriminating_experiments(
        predictive_means=predictions,
        predictive_stds=uncertainty,
        candidate_points=states,
        priors=model_priors,
        measurement_noise_std=measurement_noise_std,
        candidate_ids=candidate_ids,
        hypothesis_ids=hypothesis_ids,
        costs=costs,
        feasible=feasible,
        n_select=n_select,
        min_distance=min_distance,
        quadrature_order=quadrature_order,
        minimum_information_gain_nats=minimum_information_gain_nats,
    )
