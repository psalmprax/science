"""Experimental coordinate-lift proposer for scientific equation discovery.

The current value-once search builds univariate pieces from each supplied input,
then composes them.  The target-view search changes views of y, but neither
systematically invents a new coordinate from *several inputs* before applying
nonlinear functions.

This proposer adds data-adaptive pairwise affine coordinates and pairwise-product coordinates, with a square lift for each selected coordinate,
then searches in that lifted space.  The coordinate is selected by a cheap,
winsorised binned-profile score over several views of the target.  Candidate
expressions are mapped back to the original variables and checked there.

Status: experimental.  It is an additive proposer only: no production route,
grammar, threshold, referee or promotion rule calls it.  It does not adjudicate
its own candidates.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.recursion import value_once_search, view_search


@dataclass(frozen=True)
class _Coordinate:
    """A normalized affine combination of two observed inputs."""

    left: int
    right: int
    weights: tuple[float, float]
    center: tuple[float, float]
    scale: tuple[float, float]
    kind: str
    values: np.ndarray
    expression: sp.Expr
    profile_score: float


def _robust_center_scale(values: np.ndarray) -> tuple[float, float] | None:
    """Median and IQR scale; fall back to standard deviation for degenerate IQR."""
    center = float(np.median(values))
    q25, q75 = (float(v) for v in np.asarray(np.quantile(values, [0.25, 0.75])))
    scale = float(q75 - q25)
    magnitude = float(max(float(np.max(np.abs(values))), abs(center), float(np.finfo(float).tiny)))
    resolution_floor = 64.0 * np.finfo(float).eps * magnitude
    if not np.isfinite(scale) or scale <= resolution_floor:
        scale = float(np.std(values))
    if not np.isfinite(scale) or scale <= resolution_floor:
        return None
    return center, scale


def _budget_expired(deadline: float | None) -> bool:
    return deadline is not None and time.process_time() >= deadline


def _target_views(y: np.ndarray) -> tuple[np.ndarray, ...]:
    """Views useful for screening coordinates without assuming one target sign."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        views = [y, y * y, np.sign(y) * np.sqrt(np.abs(y))]
        max_abs = float(np.max(np.abs(y)))
        if max_abs <= 0:
            return tuple(views)
        if np.all(y > 0) or np.all(y < 0):
            views.append(np.log(np.abs(y)))
        if float(np.min(np.abs(y))) > 1e-8 * max_abs:
            views.append(1.0 / y)
    return tuple(np.asarray(view, dtype=float) for view in views)


def _profile_score(
    coordinate: np.ndarray,
    response: np.ndarray,
    coordinate_order: np.ndarray | None = None,
) -> float:
    """Baseline-adjusted fraction of response variance explained by binned coordinate means.

    This is only a cheap *search-priority* score, not a significance test and
    never an acceptance statistic.  The response is winsorized before binning
    so a single outlier cannot choose the coordinate by itself.
    """
    finite = np.isfinite(coordinate) & np.isfinite(response)
    x, y = coordinate[finite], response[finite]
    if len(x) < 40:
        return 0.0
    x_location = _robust_center_scale(x)
    y_location = _robust_center_scale(y)
    if x_location is None or y_location is None:
        return 0.0
    x = (x - x_location[0]) / x_location[1]
    y = (y - y_location[0]) / y_location[1]
    low, high = (float(v) for v in np.asarray(np.quantile(y, [0.01, 0.99])))
    y = np.clip(y, low, high)
    total = float(np.sum((y - float(np.mean(y))) ** 2))
    if total <= 1e-18:
        return 0.0
    bins = min(8, len(x) // 8)
    if coordinate_order is None:
        order = np.argsort(x, kind="stable")
    else:
        valid_indices = np.flatnonzero(finite)
        compressed_positions: np.ndarray = np.full(len(finite), -1, dtype=int)
        compressed_positions[valid_indices] = np.arange(len(valid_indices))
        ordered_original = coordinate_order[finite[coordinate_order]]
        order = compressed_positions[ordered_original]
    groups = np.array_split(order, bins)
    mean = float(np.mean(y))
    explained = sum(len(group) * (float(np.mean(y[group])) - mean) ** 2 for group in groups if len(group))
    raw = explained / total
    noise_floor = (bins - 1) / max(len(x) - 1, 1)
    return max(0.0, min(1.0, raw - noise_floor))


def _score_coordinate(
    values: np.ndarray, target_views: Sequence[np.ndarray], deadline: float | None = None,
) -> float:
    order = np.argsort(values, kind="stable")
    scores = []
    for response in target_views:
        if _budget_expired(deadline):
            break
        scores.append(_profile_score(values, response, order))
    return max(scores, default=0.0)


def _pairwise_coordinates(
    X: np.ndarray,
    names: Sequence[str],
    y: np.ndarray,
    *,
    keep: int = 16,
    deadline: float | None = None,
) -> list[_Coordinate]:
    """Build a deterministic angular grid, retaining only a bounded candidate archive."""
    if keep < 1:
        return []
    normalised: list[np.ndarray] = []
    centres: list[float] = []
    scales: list[float] = []
    for column in X.T:
        location = _robust_center_scale(column)
        if location is None:
            normalised.append(np.zeros(len(X), dtype=float))
            centres.append(float(np.median(column)))
            scales.append(1.0)
        else:
            center, scale = location
            normalised.append((column - center) / scale)
            centres.append(center)
            scales.append(scale)

    target_views = _target_views(y)
    candidates: list[_Coordinate] = []
    # Orientations are sampled over a half-circle: reversing both weights
    # describes the same coordinate up to a change in the downstream function.
    for left in range(X.shape[1]):
        if _budget_expired(deadline):
            break
        if not np.any(normalised[left]):
            continue
        for right in range(left + 1, X.shape[1]):
            if _budget_expired(deadline):
                break
            if not np.any(normalised[right]):
                continue
            for degrees in range(15, 180, 15):
                if _budget_expired(deadline):
                    break
                angle = math.radians(degrees)
                a, b = math.cos(angle), math.sin(angle)
                values = a * normalised[left] + b * normalised[right]
                score = _score_coordinate(values, target_views, deadline)
                expression = (
                    sp.Float(a, 17) * (sp.Symbol(names[left]) - sp.Float(centres[left], 17))
                    / sp.Float(scales[left], 17)
                    + sp.Float(b, 17) * (sp.Symbol(names[right]) - sp.Float(centres[right], 17))
                    / sp.Float(scales[right], 17)
                )
                candidates.append(_Coordinate(
                    left=left,
                    right=right,
                    weights=(a, b),
                    center=(centres[left], centres[right]),
                    scale=(scales[left], scales[right]),
                    kind="affine",
                    values=values,
                    expression=expression,
                    profile_score=score,
                ))
                if len(candidates) > keep:
                    candidates.sort(key=lambda item: (-item.profile_score, item.left, item.right, item.kind, item.weights))
                    del candidates[keep:]

            if _budget_expired(deadline):
                break
            # A multiplicative coordinate is qualitatively different from an
            # affine projection. It gives the search a direct representation
            # for pairwise interaction laws such as y = f(x_i * x_j).
            product_values = normalised[left] * normalised[right]
            product_score = _score_coordinate(product_values, target_views, deadline)
            product_expression = (
                (sp.Symbol(names[left]) - sp.Float(centres[left], 17))
                / sp.Float(scales[left], 17)
                * (sp.Symbol(names[right]) - sp.Float(centres[right], 17))
                / sp.Float(scales[right], 17)
            )
            candidates.append(_Coordinate(
                left=left,
                right=right,
                weights=(1.0, 1.0),
                center=(centres[left], centres[right]),
                scale=(scales[left], scales[right]),
                kind="product",
                values=product_values,
                expression=product_expression,
                profile_score=product_score,
            ))
            if len(candidates) > keep:
                candidates.sort(key=lambda item: (-item.profile_score, item.left, item.right, item.kind, item.weights))
                del candidates[keep:]
    candidates.sort(key=lambda item: (-item.profile_score, item.left, item.right, item.kind, item.weights))
    return candidates


def _candidate_proposal(
    expression: sp.Expr,
    names: Sequence[str],
    metadata: dict[str, Any],
) -> CandidateProposal:
    """Emit a scientific candidate without inventing a domain archetype."""
    formula = str(expression)
    symbols = [sp.Symbol(name) for name in names]
    function = sp.lambdify(symbols, expression, "numpy")

    def compute_score(frame: pd.DataFrame) -> np.ndarray:
        values = frame[list(names)].to_numpy(dtype=float)
        with np.errstate(all="ignore"):
            result: np.ndarray = np.asarray(function(*values.T), dtype=float) * np.ones(len(frame))
        return result

    dependencies = tuple(name for name in names if sp.Symbol(name) in expression.free_symbols)
    return CandidateProposal(
        proposer_id="coordinate_lift",
        candidate_id="coordinate_lift:" + hashlib.sha256(formula.encode()).hexdigest()[:16],
        formula=formula,
        strategy_archetype=None,
        declared_scale_invariant=False,
        declared_nominal_dependencies=dependencies,
        compute_score=compute_score,
        metadata=dict(metadata),
    )


def _context_indices(
    X: np.ndarray,
    names: Sequence[str],
    y: np.ndarray,
    excluded: set[int],
    limit: int,
    deadline: float | None = None,
) -> list[int]:
    """Select a small number of unpaired inputs that retain additional target signal."""
    if limit <= 0:
        return []
    target_views = _target_views(y)
    scored = []
    for index in range(X.shape[1]):
        if _budget_expired(deadline):
            break
        if index not in excluded:
            scored.append((_score_coordinate(X[:, index], target_views, deadline), index))
    scored.sort(key=lambda item: (-item[0], names[item[1]]))
    return [index for score, index in scored[:limit] if score > 0.0]


class CoordinateLiftProposer(ProposerBase):
    """Search nonlinear functions of data-adaptive pairwise input coordinates.

    The default function vocabulary is exactly the search-in-force vocabulary.
    A caller may explicitly supply the experimental extended vocabulary to run
    a separate ablation; doing so never changes the production grammar.
    """

    def __init__(
        self,
        *,
        target_col: str = "target",
        max_coordinates: int = 1,
        max_context_variables: int = 2,
        max_proposals: int = 8,
        functions: Sequence[str] = value_once_search.IN_FORCE_FUNCTIONS,
        max_seconds: float = 15.0,
    ) -> None:
        if max_coordinates < 1 or max_context_variables < 0 or max_proposals < 1:
            raise ValueError("coordinate, context and proposal limits must be valid")
        if not math.isfinite(float(max_seconds)) or max_seconds < 0:
            raise ValueError("max_seconds must be finite and non-negative")
        unknown = set(functions) - set(value_once_search.FUNCTIONS)
        if unknown:
            raise ValueError(f"unsupported value-once functions: {sorted(unknown)}")
        self._target_col = target_col
        self._max_coordinates = int(max_coordinates)
        self._max_context_variables = int(max_context_variables)
        self._max_proposals = int(max_proposals)
        self._functions = tuple(functions)
        self._max_seconds = float(max_seconds)
        self._failures: list[str] = []
        self._last_run: dict[str, Any] = {}

    @property
    def proposer_id(self) -> str:
        return "coordinate_lift"

    @property
    def failures(self) -> list[str]:
        return list(self._failures)

    @property
    def last_run(self) -> dict[str, Any]:
        return dict(self._last_run)

    def fit_and_propose(
        self,
        train_data: Any,
        target_col: str | None = None,
        guesses: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Sequence[CandidateProposal]:
        """Propose mapped equations within a cooperative process-CPU budget."""
        del guesses, kwargs  # this proposer constructs its own coordinates
        started = time.process_time()
        deadline = started + self._max_seconds
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or self._target_col
        names = [str(column) for column in frame.columns if column != target]
        if len(names) < 2:
            self._last_run = {
                "status": "skipped", "reason": "at least two inputs are required",
                "budget_seconds": self._max_seconds, "cpu_seconds": round(time.process_time() - started, 6),
                "budget_exhausted": False, "coordinates_attempted": 0, "candidates": 0,
            }
            return ()

        X = frame[names].to_numpy(dtype=float)
        y = frame[target].to_numpy(dtype=float)
        if len(y) < 40 or not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            self._last_run = {
                "status": "skipped", "reason": "requires at least 40 finite training rows",
                "budget_seconds": self._max_seconds, "cpu_seconds": round(time.process_time() - started, 6),
                "budget_exhausted": False, "coordinates_attempted": 0, "candidates": 0,
            }
            return ()
        self._failures = []
        if _budget_expired(deadline):
            self._last_run = {
                "status": "budget_exhausted", "budget_seconds": self._max_seconds,
                "cpu_seconds": round(time.process_time() - started, 6), "budget_exhausted": True,
                "coordinates_retained": 0, "coordinates_attempted": 0, "candidates": 0,
                "failures": [],
            }
            return ()

        coordinates = _pairwise_coordinates(X, names, y, keep=self._max_coordinates, deadline=deadline)
        selected = [item for item in coordinates if item.profile_score > 0.0][:self._max_coordinates]
        if not selected:
            exhausted = _budget_expired(deadline)
            self._last_run = {
                "status": "budget_exhausted" if exhausted else "no_coordinate_signal",
                "coordinates_retained": len(coordinates),
                "coordinates_attempted": 0,
                "candidates": 0,
                "failures": [],
                "budget_seconds": self._max_seconds,
                "cpu_seconds": round(time.process_time() - started, 6),
                "budget_exhausted": exhausted,
            }
            return ()

        proposals: list[tuple[float, CandidateProposal]] = []
        seen: set[str] = set()
        searches: list[dict[str, Any]] = []
        symbols = {name: sp.Symbol(name) for name in names}
        coordinates_attempted = 0
        for rank, coordinate in enumerate(selected):
            if _budget_expired(deadline):
                break
            context = _context_indices(
                X, names, y, {coordinate.left, coordinate.right}, self._max_context_variables, deadline
            )
            if _budget_expired(deadline):
                break
            coordinate_name = f"__mosaic_coordinate_{rank}"
            square_name = f"__mosaic_coordinate_{rank}_square"
            columns = [coordinate.values, coordinate.values ** 2]
            augmented_names = [coordinate_name, square_name]
            substitutions = {
                sp.Symbol(coordinate_name): coordinate.expression,
                sp.Symbol(square_name): coordinate.expression ** 2,
            }
            for context_index in context:
                context_name = f"__mosaic_context_{context_index}"
                columns.append(X[:, context_index])
                augmented_names.append(context_name)
                substitutions[sp.Symbol(context_name)] = symbols[names[context_index]]

            augmented = pd.DataFrame(dict(zip(augmented_names, columns, strict=True)))
            augmented[target] = y
            remaining = max(0.0, deadline - time.process_time())
            try:
                found = view_search.search(
                    augmented[augmented_names].to_numpy(dtype=float),
                    y,
                    augmented_names,
                    self._functions,
                    max_seconds=remaining,
                )
            except Exception as exc:  # noqa: BLE001 - record this coordinate's failed search and continue
                self._failures.append(
                    f"{names[coordinate.left]}:{names[coordinate.right]}: {type(exc).__name__}: {exc}"[:240]
                )
                searches.append({
                    "pair": [names[coordinate.left], names[coordinate.right]],
                    "coordinate_type": coordinate.kind,
                    "profile_score": coordinate.profile_score,
                    "context": [names[index] for index in context],
                    "candidates": 0,
                    "seconds": round(time.process_time() - started, 6),
                    "view_seconds": 0.0,
                    "failure_type": type(exc).__name__,
                })
                continue

            coordinates_attempted += 1
            searches.append({
                "pair": [names[coordinate.left], names[coordinate.right]],
                "weights": list(coordinate.weights),
                "coordinate_type": coordinate.kind,
                "profile_score": coordinate.profile_score,
                "context": [names[index] for index in context],
                "candidates": len(found.get("candidates", [])),
                "seconds": found.get("seconds", 0.0),
                "view_seconds": found.get("view_seconds", 0.0),
                "budget_exhausted": bool(found.get("budget_exhausted", False)),
            })
            local_symbols = {name: sp.Symbol(name) for name in augmented_names}
            for candidate in found.get("candidates", []):
                if _budget_expired(deadline):
                    break
                try:
                    expression = sp.sympify(str(candidate["law"]), locals=local_symbols)
                    mapped = expression.xreplace(substitutions)
                    if not mapped.free_symbols or not mapped.free_symbols.issubset(set(symbols.values())):
                        continue
                    # Preserve the data-derived coordinate from the lifted fit;
                    # mapping is checked on original inputs without re-optimizing it.
                    error = value_once_search._table_error(mapped, names, X, y)
                    if error is None:
                        continue
                    size = value_once_search.size_of(mapped)
                    bits = value_once_search.description_bits(error, size, len(y))
                    key = sp.srepr(mapped)
                    if key in seen:
                        continue
                    seen.add(key)
                    proposal = _candidate_proposal(
                        mapped,
                        names,
                        metadata={
                            "search": "pairwise_coordinate_lift",
                            "coordinate": str(coordinate.expression),
                            "coordinate_type": coordinate.kind,
                            "coordinate_pair": [names[coordinate.left], names[coordinate.right]],
                            "coordinate_weights": list(coordinate.weights),
                            "coordinate_profile_score": coordinate.profile_score,
                            "context_variables": [names[index] for index in context],
                            "target_view": candidate.get("view", "plain"),
                            "function_vocabulary": list(self._functions),
                            "development_table_error": error,
                            "description_bits": bits,
                        },
                    )
                    proposals.append((bits, proposal))
                except (KeyError, TypeError, ValueError, sp.SympifyError):
                    continue
            if _budget_expired(deadline) or bool(found.get("budget_exhausted", False)):
                break

        proposals.sort(key=lambda item: (item[0], item[1].formula))
        result = [proposal for _, proposal in proposals[:self._max_proposals]]
        elapsed = time.process_time() - started
        exhausted = _budget_expired(deadline)
        self._last_run = {
            "status": "proposed" if result else ("budget_exhausted" if exhausted else "no_candidates"),
            "coordinates_retained": len(coordinates),
            "coordinates_attempted": coordinates_attempted,
            "coordinates_searched": searches,
            "candidates": len(result),
            "failures": list(self._failures),
            "function_vocabulary": list(self._functions),
            "budget_seconds": self._max_seconds,
            "cpu_seconds": round(elapsed, 6),
            "budget_exhausted": exhausted,
        }
        return tuple(result)
