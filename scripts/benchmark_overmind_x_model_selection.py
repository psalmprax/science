"""Development-tuned model selection for mixed-mechanism ODE discovery.

A development seed family selects global thresholds by trajectory-level CV.
A disjoint held-out seed family is evaluated once with those frozen thresholds.
No ground-truth equation, coefficient, or candidate list is passed to learners.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.benchmark_overmind_x_end_to_end import (
    NOISE,
    SYSTEMS,
    library,
    rhs,
    system_coefficients,
    trajectories,
    truth_support,
)

DEV_SEED = 20261206
HELDOUT_SEED = 20270119
THRESHOLDS = (0.025, 0.05, 0.08, 0.12, 0.18, 0.25)
STABILITY_FREQUENCY = 2 / 3
TRAJECTORY_ROWS = 501


def trajectory_blocks(values: np.ndarray) -> list[np.ndarray]:
    if len(values) != 3 * TRAJECTORY_ROWS:
        raise ValueError("expected exactly three concatenated trajectories")
    return [values[i * TRAJECTORY_ROWS:(i + 1) * TRAJECTORY_ROWS]
            for i in range(3)]


def stlsq(design: np.ndarray, target: np.ndarray, threshold: float) -> np.ndarray:
    """Sequential thresholded least squares with normalized columns and refits."""
    scale = np.linalg.norm(design, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    normalized = design / scale
    beta = np.linalg.lstsq(normalized, target, rcond=1e-10)[0]
    for _ in range(20):
        support = np.abs(beta) >= threshold
        updated = np.zeros_like(beta)
        for output in range(target.shape[1]):
            active = np.flatnonzero(support[:, output])
            if len(active):
                updated[active, output] = np.linalg.lstsq(
                    normalized[:, active], target[:, output], rcond=1e-10
                )[0]
        if np.array_equal(updated != 0.0, beta != 0.0):
            beta = updated
            break
        beta = updated
    return beta / scale[:, None]


def refit_support(design: np.ndarray, target: np.ndarray,
                  support: np.ndarray) -> np.ndarray:
    """Unbiased least-squares refit on a fixed, externally selected support."""
    scale = np.linalg.norm(design, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    normalized = design / scale
    beta = np.zeros((design.shape[1], target.shape[1]))
    for output in range(target.shape[1]):
        active = np.flatnonzero(support[:, output])
        if len(active):
            beta[active, output] = np.linalg.lstsq(
                normalized[:, active], target[:, output], rcond=1e-10
            )[0] / scale[active]
    return beta


def validation_objective(coefficients: np.ndarray, design: np.ndarray,
                         target: np.ndarray) -> float:
    """Held-trajectory log relative SSE plus a BIC-style support penalty."""
    residual = target - design @ coefficients
    centered = target - np.mean(target, axis=0, keepdims=True)
    relative_sse = float(np.sum(residual ** 2) /
                         max(float(np.sum(centered ** 2)), 1e-15))
    active_terms = int(np.sum(np.abs(coefficients) > 1e-12))
    n = max(len(target), 2)
    return float(np.log(max(relative_sse, 1e-15)) +
                 active_terms * np.log(n) / n)


def tune_threshold(seed: int, n_systems: int, expanded: bool) -> dict[str, Any]:
    """Select one global threshold using development systems only."""
    objectives = {value: [] for value in THRESHOLDS}
    for system_id in range(n_systems):
        states, rates, _ = trajectories(seed, system_id, noisy=True)
        state_blocks = trajectory_blocks(states)
        rate_blocks = trajectory_blocks(rates)
        for validation_index in range(3):
            train_x = np.concatenate([x for i, x in enumerate(state_blocks)
                                      if i != validation_index])
            train_y = np.concatenate([y for i, y in enumerate(rate_blocks)
                                      if i != validation_index])
            valid_x = state_blocks[validation_index]
            valid_y = rate_blocks[validation_index]
            train_design, _ = library(train_x, expanded)
            valid_design, _ = library(valid_x, expanded)
            for threshold in THRESHOLDS:
                coefficients = stlsq(train_design, train_y, threshold)
                objectives[threshold].append(
                    validation_objective(coefficients, valid_design, valid_y)
                )
    means = {str(value): float(np.mean(scores))
             for value, scores in objectives.items()}
    selected = min(THRESHOLDS, key=lambda value: means[str(value)])
    return {"selected_threshold": selected, "mean_cv_objective": means[str(selected)],
            "all_threshold_objectives": means,
            "development_seed": seed, "development_systems": n_systems}


def map_coefficients(coefficients: np.ndarray, names: tuple[str, ...],
                     expanded_names: tuple[str, ...]) -> np.ndarray:
    mapped = np.zeros((len(expanded_names), coefficients.shape[1]))
    lookup = {name: index for index, name in enumerate(expanded_names)}
    for index, name in enumerate(names):
        mapped[lookup[name], :] = coefficients[index, :]
    return mapped


def evaluate_method(method: str, seed: int, n_systems: int,
                    threshold: float) -> dict[str, Any]:
    _, expanded_names = library(np.zeros((1, 3)), True)
    truth = truth_support((), expanded_names)
    aggregate = {"tp": 0, "fp": 0, "fn": 0, "rhs_errors": [],
                 "coefficient_errors": [], "selected_terms": []}
    per_system = []
    elapsed_start = time.perf_counter()
    fit_count = 0

    for system_id in range(n_systems):
        states, rates, _ = trajectories(seed, system_id, noisy=True)
        held_states, _, held_clean = trajectories(
            seed, system_id, noisy=False, initial_seed_offset=900_001
        )
        state_blocks = trajectory_blocks(states)
        rate_blocks = trajectory_blocks(rates)
        expanded = method != "polynomial_cv"
        all_design, names = library(states, expanded)
        held_design, _ = library(held_states, expanded)

        if method == "expanded_stability":
            fold_supports = []
            for omitted in range(3):
                fold_x = np.concatenate([x for i, x in enumerate(state_blocks)
                                          if i != omitted])
                fold_y = np.concatenate([y for i, y in enumerate(rate_blocks)
                                          if i != omitted])
                fold_design, _ = library(fold_x, True)
                fold_coefficients = stlsq(fold_design, fold_y, threshold)
                fit_count += 1
                fold_supports.append(np.abs(fold_coefficients) > 1e-12)
            frequencies = np.mean(np.stack(fold_supports), axis=0)
            consensus = frequencies >= STABILITY_FREQUENCY
            coefficients = refit_support(all_design, rates, consensus)
            fit_count += 1
        else:
            fit_threshold = 0.08 if method == "expanded_fixed_008" else threshold
            coefficients = stlsq(all_design, rates, fit_threshold)
            fit_count += 1

        # Evaluator-only ground truth is fetched after the learner has produced its model.
        held_coefficients, _ = system_coefficients(seed, system_id)
        exact_held_rates = rhs(held_clean, held_coefficients)
        mapped = map_coefficients(coefficients, names, expanded_names)
        support = np.abs(mapped) > 1e-12
        tp = int(np.sum(support & truth))
        fp = int(np.sum(support & ~truth))
        fn = int(np.sum(~support & truth))
        aggregate["tp"] += tp
        aggregate["fp"] += fp
        aggregate["fn"] += fn
        rhs_error = float(np.linalg.norm(held_design @ coefficients - exact_held_rates) /
                          max(np.linalg.norm(exact_held_rates), 1e-12))
        truth_coefficients, truth_names = system_coefficients(seed, system_id)
        true_mapped = map_coefficients(truth_coefficients.T, truth_names, expanded_names)
        coefficient_error = float(np.linalg.norm(mapped - true_mapped) /
                                  max(np.linalg.norm(true_mapped), 1e-12))
        selected = int(np.sum(support))
        aggregate["rhs_errors"].append(rhs_error)
        aggregate["coefficient_errors"].append(coefficient_error)
        aggregate["selected_terms"].append(selected)
        per_system.append({"system": system_id, "tp": tp, "fp": fp, "fn": fn,
                           "heldout_rhs_relative_error": rhs_error,
                           "relative_coefficient_error": coefficient_error,
                           "selected_terms": selected})

    tp, fp, fn = aggregate["tp"], aggregate["fp"], aggregate["fn"]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "method": method,
        "threshold": threshold if method != "expanded_fixed_008" else 0.08,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-15),
        "false_terms": fp, "missed_terms": fn,
        "mean_heldout_rhs_relative_error": float(np.mean(aggregate["rhs_errors"])),
        "median_heldout_rhs_relative_error": float(np.median(aggregate["rhs_errors"])),
        "mean_relative_coefficient_error": float(np.mean(aggregate["coefficient_errors"])),
        "mean_selected_terms": float(np.mean(aggregate["selected_terms"])),
        "fit_calls": fit_count,
        "elapsed_seconds": float(time.perf_counter() - elapsed_start),
        "per_system": per_system,
    }


def run(dev_systems: int = SYSTEMS, heldout_systems: int = SYSTEMS) -> dict[str, Any]:
    if dev_systems < 8 or heldout_systems < 8:
        raise ValueError("at least eight development and held-out systems are required")
    poly_tuning = tune_threshold(DEV_SEED, dev_systems, expanded=False)
    expanded_tuning = tune_threshold(DEV_SEED, dev_systems, expanded=True)
    thresholds = {
        "polynomial_cv": float(poly_tuning["selected_threshold"]),
        "expanded_cv": float(expanded_tuning["selected_threshold"]),
    }
    methods = [
        evaluate_method("polynomial_cv", HELDOUT_SEED, heldout_systems,
                        thresholds["polynomial_cv"]),
        evaluate_method("expanded_fixed_008", HELDOUT_SEED, heldout_systems, 0.08),
        evaluate_method("expanded_cv", HELDOUT_SEED, heldout_systems,
                        thresholds["expanded_cv"]),
        evaluate_method("expanded_stability", HELDOUT_SEED, heldout_systems,
                        thresholds["expanded_cv"]),
    ]
    return {
        "benchmark": "OVERMIND-X-MODEL-SELECTION-002",
        "development": {
            "seed": DEV_SEED, "systems": dev_systems,
            "polynomial": poly_tuning, "expanded": expanded_tuning,
        },
        "heldout": {
            "seed": HELDOUT_SEED, "systems": heldout_systems,
            "trajectories_per_system": 3,
            "observation_noise_sd": NOISE,
            "heldout_initial_conditions": "independent seed offset; same hidden system coefficients",
        },
        "methods": methods,
        "selection_policy": (
            "Global thresholds are selected by leave-one-trajectory-out development CV. "
            "Held-out seed family is not used for tuning. Stability selection retains terms "
            "present in at least two of three leave-one-trajectory-out fits."
        ),
        "limitations": (
            "Synthetic finite grammar; no production APEDP referee, PySR, or independent "
            "SINDy implementation is included. This is a model-selection study, not a "
            "frontier-model comparison or a claim of general STEM discovery."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-systems", type=int, default=SYSTEMS)
    parser.add_argument("--heldout-systems", type=int, default=SYSTEMS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.dev_systems, args.heldout_systems)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
