"""Trust-region active design for separating rival ODE laws.

Unlike box-wide disagreement maximisation, this selector only proposes states near
observed states. It balances rival separation against local support and returns a
diverse batch. It is a proposer of measurements, never an adjudicator: observations
must still pass through the existing confirmation/referee path.

Status: experimental. See docs/PREREG-OVERMIND-X-ACTIVE-DESIGN-001.md.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import sympy as sp

from apedp_dyn.discovery_l2 import deciding_measurement as dm


@dataclass(frozen=True)
class ActiveDesignPoint:
    """A proposed state and auditable reasons for selecting it."""

    point: tuple[float, ...]
    score: float
    disagreement_sd: float
    support_distance: float
    pair: tuple[int, int]


def _validate(
    rivals: Sequence[str | sp.Expr],
    names: Sequence[str],
    observed_states: np.ndarray,
    noise_sd: float,
    count: int,
    cloud_size: int,
    trust_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    states = np.asarray(observed_states, dtype=float)
    if states.ndim != 2 or states.shape[1] != len(names) or len(states) < 2:
        raise ValueError("observed_states must be 2-D with at least two rows and one column per name")
    if not np.all(np.isfinite(states)):
        raise ValueError("observed_states must contain only finite values")
    if len(rivals) < 2:
        raise ValueError("at least two rival laws are required")
    if len(set(names)) != len(names) or not names:
        raise ValueError("variable names must be non-empty and unique")
    if not np.isfinite(noise_sd) or noise_sd <= 0:
        raise ValueError("noise_sd must be finite and positive")
    if count < 1 or cloud_size < count:
        raise ValueError("count must be positive and cloud_size must be at least count")
    if not np.isfinite(trust_radius) or trust_radius <= 0:
        raise ValueError("trust_radius must be finite and positive")
    scale = np.std(states, axis=0)
    fallback = np.ptp(states, axis=0)
    scale = np.where(scale > 1e-12, scale, np.where(fallback > 1e-12, fallback, 1.0))
    return states, scale


def _cloud(
    states: np.ndarray, scale: np.ndarray, *, cloud_size: int, seed: int, jitter_scale: float
) -> np.ndarray:
    """Bootstrap observed states and perturb them in dimensionless coordinates."""
    if not np.isfinite(jitter_scale) or jitter_scale <= 0:
        raise ValueError("jitter_scale must be finite and positive")
    rng = np.random.default_rng(seed)
    anchors = states[rng.integers(0, len(states), size=cloud_size)]
    perturbation = rng.normal(size=anchors.shape) * scale * jitter_scale
    low = states.min(axis=0) - 2.0 * scale * jitter_scale
    high = states.max(axis=0) + 2.0 * scale * jitter_scale
    return cast(np.ndarray, np.clip(anchors + perturbation, low, high))


#: The most numbers one block of the distance computation may hold. Taken whole,
#: the computation builds an array of cloud points x observed states x dimensions,
#: and its square beside it: at 4,096 cloud points, 20,000 observed states and
#: three dimensions that is 2 GB, twice.
_DISTANCE_BLOCK_NUMBERS = 4_000_000


def _support_distance(points: np.ndarray, states: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Distance of each point from its nearest observed state, in units of ``scale``.

    Taken a block of points at a time, so the memory in use is bounded whatever
    the number of observed states. Every number goes through the arithmetic it
    would go through in one piece, so the result is the same to the last bit
    (``tests/test_ode_active_design_bounds.py``).
    """
    numbers_per_point = max(1, states.shape[0] * states.shape[1])
    block = max(1, _DISTANCE_BLOCK_NUMBERS // numbers_per_point)
    nearest: np.ndarray = np.empty(len(points), dtype=float)
    for start in range(0, len(points), block):
        delta = (points[start:start + block, None, :] - states[None, :, :]) / scale
        nearest[start:start + block] = np.sqrt(np.min(np.sum(delta * delta, axis=2), axis=1))
    return nearest


def _greedy_separated(
    points: np.ndarray, order: Sequence[int], scale: np.ndarray, count: int, min_separation: float
) -> list[int]:
    if min_separation < 0 or not np.isfinite(min_separation):
        raise ValueError("min_separation must be finite and non-negative")
    chosen: list[int] = []
    for raw_index in order:
        index = int(raw_index)
        if all(np.linalg.norm((points[index] - points[j]) / scale) >= min_separation for j in chosen):
            chosen.append(index)
            if len(chosen) == count:
                break
    return chosen


def select_active_points(
    rivals: Sequence[str | sp.Expr],
    names: Sequence[str],
    observed_states: np.ndarray,
    *,
    noise_sd: float,
    count: int = 8,
    cloud_size: int = 4096,
    seed: int = 0,
    trust_radius: float = 0.75,
    jitter_scale: float = 0.5,
    min_separation: float = 0.15,
) -> list[ActiveDesignPoint]:
    """Select diverse, locally supported states where rival predictions separate.

    Candidate states are perturbations of observed states. A hard trust-region
    cutoff rejects points too far from observed support; a Gaussian support
    weight further penalises extrapolation. noise_sd is in target-variable units.
    """
    states, scale = _validate(rivals, names, observed_states, noise_sd, count, cloud_size, trust_radius)
    points = _cloud(states, scale, cloud_size=cloud_size, seed=seed, jitter_scale=jitter_scale)
    predictions = dm.predictions(rivals, names, points)
    finite = np.isfinite(predictions)
    usable = finite.sum(axis=0) >= 2
    high = np.max(np.where(finite, predictions, -np.inf), axis=0)
    low = np.min(np.where(finite, predictions, np.inf), axis=0)
    disagreement = np.where(usable, (high - low) / noise_sd, 0.0)
    pairs: np.ndarray = np.zeros((len(points), 2), dtype=int)
    for j in range(len(points)):
        indices = np.flatnonzero(finite[:, j])
        if len(indices) >= 2:
            local = predictions[indices, j]
            pairs[j] = (int(indices[np.argmin(local)]), int(indices[np.argmax(local)]))
    distance = _support_distance(points, states, scale)
    supported = distance <= trust_radius
    support_weight = np.exp(-0.5 * (distance / trust_radius) ** 2)
    scores = np.where(supported, disagreement * support_weight, 0.0)
    order = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
    selected = _greedy_separated(points, order, scale, count, min_separation)
    return [
        ActiveDesignPoint(
            point=tuple(float(v) for v in points[i]),
            score=float(scores[i]),
            disagreement_sd=float(disagreement[i]),
            support_distance=float(distance[i]),
            pair=(int(pairs[i, 0]), int(pairs[i, 1])),
        )
        for i in selected
    ]


def select_random_points(
    rivals: Sequence[str | sp.Expr],
    names: Sequence[str],
    observed_states: np.ndarray,
    *,
    count: int = 8,
    cloud_size: int = 4096,
    seed: int = 0,
    trust_radius: float = 0.75,
    jitter_scale: float = 0.5,
    min_separation: float = 0.15,
) -> list[tuple[float, ...]]:
    """Matched random control drawn from the same supported candidate cloud."""
    states, scale = _validate(rivals, names, observed_states, 1.0, count, cloud_size, trust_radius)
    points = _cloud(states, scale, cloud_size=cloud_size, seed=seed, jitter_scale=jitter_scale)
    distance = _support_distance(points, states, scale)
    eligible = np.flatnonzero(distance <= trust_radius)
    rng = np.random.default_rng(seed + 1)
    selected = _greedy_separated(
        points, [int(i) for i in rng.permutation(eligible)], scale, count, min_separation
    )
    return [tuple(float(v) for v in points[i]) for i in selected]
