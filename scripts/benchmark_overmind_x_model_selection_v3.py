"""Model-selection v3: persistent excitation, RMS scaling and a separate held-out family.

Development-only cross-validation selects global thresholds. A disjoint held-out
coefficient/initial-condition seed family is evaluated once with frozen choices.
The learner sees only noisy trajectories and their numerical derivatives.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

DEV_SEED = 20261206
HELDOUT_SEED = 20270203
SYSTEMS = 24
TRAIN_TRAJECTORIES = 8
HELDOUT_TRAJECTORIES = 8
SAMPLES = 201
DT = 0.01
NOISE = 0.001
THRESHOLDS = (0.005, 0.01, 0.02, 0.04, 0.08)
STABILITY_FREQUENCY = 0.75

POLY_NAMES = ("1", "x", "y", "z", "x^2", "xy", "xz", "y^2", "yz", "z^2")
EXTRA_NAMES = ("sin(x)", "sin(y)", "sin(z)", "cos(x)", "cos(y)", "cos(z)",
               "x/(1+y^2)", "y/(1+z^2)", "z/(1+x^2)")
TRUE_TERM_NAMES = (
    ("x", "y", "sin(z)"),
    ("y", "xz", "y/(1+z^2)"),
    ("z", "sin(x)", "x/(1+y^2)", "xy"),
)
SYSTEM_TERM_NAMES = ("x", "y", "z", "xz", "sin(z)", "y/(1+z^2)",
                     "sin(x)", "x/(1+y^2)", "xy")


def system_coefficients(seed: int, system_id: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1009 * system_id)
    coefficients = np.zeros((3, len(SYSTEM_TERM_NAMES)))
    coefficients[0, [0, 1, 4]] = [
        -rng.uniform(0.25, 0.55), rng.uniform(0.08, 0.18), rng.uniform(0.06, 0.14)
    ]
    coefficients[1, [1, 3, 5]] = [
        -rng.uniform(0.20, 0.50), rng.uniform(0.04, 0.10), rng.uniform(0.05, 0.12)
    ]
    coefficients[2, [2, 6, 7, 8]] = [
        -rng.uniform(0.20, 0.45), rng.uniform(0.04, 0.09),
        rng.uniform(0.04, 0.09), rng.uniform(0.03, 0.08)
    ]
    return coefficients


def rhs(states: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(states, dtype=float).T
    terms = np.column_stack([
        x, y, z, x * z, np.sin(z), y / (1.0 + z * z),
        np.sin(x), x / (1.0 + y * y), x * y,
    ])
    return terms @ coefficients.T


def simulate(seed: int, system_id: int, *, noisy: bool,
             n_trajectories: int, initial_seed_offset: int = 0
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coefficients = system_coefficients(seed, system_id)
    rng = np.random.default_rng(seed + 77_777 * system_id + initial_seed_offset)
    time_grid = np.linspace(0.0, DT * (SAMPLES - 1), SAMPLES)
    all_states, all_rates, all_clean = [], [], []
    for initial in rng.uniform(-4.0, 4.0, size=(n_trajectories, 3)):
        solution = solve_ivp(
            lambda _t, state: rhs(state[None, :], coefficients)[0],
            (time_grid[0], time_grid[-1]), initial, t_eval=time_grid,
            rtol=1e-8, atol=1e-10,
        )
        if not solution.success or not np.all(np.isfinite(solution.y)):
            raise RuntimeError(f"integration failed for system {system_id}")
        clean = solution.y.T
        observed = clean + (rng.normal(0.0, NOISE, clean.shape) if noisy else 0.0)
        rates = savgol_filter(observed, 21, 3, deriv=1, delta=DT, axis=0)
        all_states.append(observed)
        all_rates.append(rates)
        all_clean.append(clean)
    return np.stack(all_states), np.stack(all_rates), np.stack(all_clean)


def library(states: np.ndarray, expanded: bool) -> tuple[np.ndarray, tuple[str, ...]]:
    x, y, z = np.asarray(states, dtype=float).T
    columns = [np.ones_like(x), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z]
    names = list(POLY_NAMES)
    if expanded:
        columns += [
            np.sin(x), np.sin(y), np.sin(z), np.cos(x), np.cos(y), np.cos(z),
            x / (1.0 + y*y), y / (1.0 + z*z), z / (1.0 + x*x),
        ]
        names += list(EXTRA_NAMES)
    return np.column_stack(columns), tuple(names)


def trajectory_blocks(values: np.ndarray) -> list[np.ndarray]:
    if values.ndim != 3 or values.shape[0] != TRAIN_TRAJECTORIES:
        raise ValueError(f"expected ({TRAIN_TRAJECTORIES}, samples, variables) trajectory tensor")
    return [values[index] for index in range(values.shape[0])]


def stlsq(design: np.ndarray, target: np.ndarray, threshold: float) -> np.ndarray:
    """STLSQ with RMS scaling, so thresholds remain in response-scale units."""
    scale = np.sqrt(np.mean(design ** 2, axis=0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    normalized = design / scale
    beta = np.linalg.lstsq(normalized, target, rcond=1e-10)[0]
    for _ in range(20):
        selected = np.abs(beta) >= threshold
        updated = np.zeros_like(beta)
        for output in range(target.shape[1]):
            active = np.flatnonzero(selected[:, output])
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
    scale = np.sqrt(np.mean(design ** 2, axis=0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    normalized = design / scale
    coefficients = np.zeros((design.shape[1], target.shape[1]))
    for output in range(target.shape[1]):
        active = np.flatnonzero(support[:, output])
        if len(active):
            coefficients[active, output] = (
                np.linalg.lstsq(normalized[:, active], target[:, output], rcond=1e-10)[0]
                / scale[active]
            )
    return coefficients


def validation_objective(coefficients: np.ndarray, design: np.ndarray,
                         target: np.ndarray) -> float:
    residual = target - design @ coefficients
    centered = target - np.mean(target, axis=0, keepdims=True)
    relative_sse = float(np.sum(residual ** 2) /
                         max(float(np.sum(centered ** 2)), 1e-15))
    active_terms = int(np.sum(np.abs(coefficients) > 1e-12))
    n = max(len(target), 2)
    return float(np.log(max(relative_sse, 1e-15)) +
                 active_terms * np.log(n) / n)


def tune_threshold(seed: int, n_systems: int, expanded: bool) -> dict[str, Any]:
    objectives = {threshold: [] for threshold in THRESHOLDS}
    for system_id in range(n_systems):
        states, rates, _ = simulate(
            seed, system_id, noisy=True, n_trajectories=TRAIN_TRAJECTORIES
        )
        state_blocks, rate_blocks = trajectory_blocks(states), trajectory_blocks(rates)
        for validation_index in range(TRAIN_TRAJECTORIES):
            train_states = np.concatenate([
                block for index, block in enumerate(state_blocks) if index != validation_index
            ])
            train_rates = np.concatenate([
                block for index, block in enumerate(rate_blocks) if index != validation_index
            ])
            validation_states = state_blocks[validation_index]
            validation_rates = rate_blocks[validation_index]
            train_design, _ = library(train_states, expanded)
            validation_design, _ = library(validation_states, expanded)
            for threshold in THRESHOLDS:
                fitted = stlsq(train_design, train_rates, threshold)
                objectives[threshold].append(
                    validation_objective(fitted, validation_design, validation_rates)
                )
    means = {str(threshold): float(np.mean(values))
             for threshold, values in objectives.items()}
    selected = min(THRESHOLDS, key=lambda threshold: means[str(threshold)])
    return {
        "selected_threshold": selected,
        "mean_cv_objective": means[str(selected)],
        "all_threshold_objectives": means,
        "development_seed": seed,
        "development_systems": n_systems,
    }


def truth_support(names: tuple[str, ...]) -> np.ndarray:
    support = np.zeros((len(names), 3), dtype=bool)
    indices = {name: index for index, name in enumerate(names)}
    for output, terms in enumerate(TRUE_TERM_NAMES):
        for term in terms:
            support[indices[term], output] = True
    return support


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
    truth = truth_support(expanded_names)
    totals = {"tp": 0, "fp": 0, "fn": 0}
    rhs_errors, coefficient_errors, selected_terms = [], [], []
    per_system = []
    started = time.perf_counter()
    fit_calls = 0

    for system_id in range(n_systems):
        states, rates, _ = simulate(
            seed, system_id, noisy=True, n_trajectories=TRAIN_TRAJECTORIES
        )
        held_states, _, held_clean = simulate(
            seed, system_id, noisy=False, n_trajectories=HELDOUT_TRAJECTORIES,
            initial_seed_offset=900_001,
        )
        state_blocks, rate_blocks = trajectory_blocks(states), trajectory_blocks(rates)
        flat_states, flat_rates = np.concatenate(states), np.concatenate(rates)
        expanded = method != "polynomial_cv"
        design, names = library(flat_states, expanded)
        held_design, _ = library(np.concatenate(held_states), expanded)

        if method == "expanded_stability":
            fold_supports = []
            for omitted in range(TRAIN_TRAJECTORIES):
                fold_states = np.concatenate([
                    block for index, block in enumerate(state_blocks) if index != omitted
                ])
                fold_rates = np.concatenate([
                    block for index, block in enumerate(rate_blocks) if index != omitted
                ])
                fold_design, _ = library(fold_states, True)
                fold_coefficients = stlsq(fold_design, fold_rates, threshold)
                fold_supports.append(np.abs(fold_coefficients) > 1e-12)
                fit_calls += 1
            frequency = np.mean(np.stack(fold_supports), axis=0)
            consensus = frequency >= STABILITY_FREQUENCY
            coefficients = refit_support(design, flat_rates, consensus)
            fit_calls += 1
        else:
            fit_threshold = 0.02 if method == "expanded_fixed_002" else threshold
            coefficients = stlsq(design, flat_rates, fit_threshold)
            fit_calls += 1

        # Hidden equations and coefficients are evaluator-only and fetched after fitting.
        true_coefficients = system_coefficients(seed, system_id)
        true_names = SYSTEM_TERM_NAMES
        true_rates = np.concatenate([
            rhs(path, true_coefficients) for path in held_clean
        ])
        mapped = map_coefficients(coefficients, names, expanded_names)
        true_mapped = map_coefficients(true_coefficients.T, true_names, expanded_names)
        support = np.abs(mapped) > 1e-12
        tp = int(np.sum(support & truth))
        fp = int(np.sum(support & ~truth))
        fn = int(np.sum(~support & truth))
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        rhs_error = float(np.linalg.norm(held_design @ coefficients - true_rates) /
                          max(np.linalg.norm(true_rates), 1e-12))
        coefficient_error = float(np.linalg.norm(mapped - true_mapped) /
                                  max(np.linalg.norm(true_mapped), 1e-12))
        selected = int(np.sum(support))
        rhs_errors.append(rhs_error)
        coefficient_errors.append(coefficient_error)
        selected_terms.append(selected)
        per_system.append({
            "system": system_id, "tp": tp, "fp": fp, "fn": fn,
            "heldout_rhs_relative_error": rhs_error,
            "relative_coefficient_error": coefficient_error,
            "selected_terms": selected,
        })

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "method": method,
        "threshold": 0.02 if method == "expanded_fixed_002" else threshold,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-15),
        "false_terms": fp, "missed_terms": fn,
        "mean_heldout_rhs_relative_error": float(np.mean(rhs_errors)),
        "median_heldout_rhs_relative_error": float(np.median(rhs_errors)),
        "mean_relative_coefficient_error": float(np.mean(coefficient_errors)),
        "mean_selected_terms": float(np.mean(selected_terms)),
        "fit_calls": fit_calls,
        "elapsed_seconds": float(time.perf_counter() - started),
        "per_system": per_system,
    }


def run(dev_systems: int = SYSTEMS, heldout_systems: int = SYSTEMS) -> dict[str, Any]:
    if dev_systems < 8 or heldout_systems < 8:
        raise ValueError("at least eight development and held-out systems are required")
    polynomial_tuning = tune_threshold(DEV_SEED, dev_systems, expanded=False)
    expanded_tuning = tune_threshold(DEV_SEED, dev_systems, expanded=True)
    polynomial_threshold = float(polynomial_tuning["selected_threshold"])
    expanded_threshold = float(expanded_tuning["selected_threshold"])
    methods = [
        evaluate_method("polynomial_cv", HELDOUT_SEED, heldout_systems, polynomial_threshold),
        evaluate_method("expanded_fixed_002", HELDOUT_SEED, heldout_systems, 0.02),
        evaluate_method("expanded_cv", HELDOUT_SEED, heldout_systems, expanded_threshold),
        evaluate_method("expanded_stability", HELDOUT_SEED, heldout_systems, expanded_threshold),
    ]
    return {
        "benchmark": "OVERMIND-X-MODEL-SELECTION-003",
        "development": {
            "seed": DEV_SEED, "systems": dev_systems,
            "polynomial": polynomial_tuning, "expanded": expanded_tuning,
        },
        "heldout": {
            "seed": HELDOUT_SEED, "systems": heldout_systems,
            "training_trajectories_per_system": TRAIN_TRAJECTORIES,
            "heldout_trajectories_per_system": HELDOUT_TRAJECTORIES,
            "samples_per_trajectory": SAMPLES,
            "initial_condition_range": [-4.0, 4.0],
            "observation_noise_sd": NOISE,
            "heldout_initial_conditions": "independent seed offset; same hidden system coefficients",
        },
        "methods": methods,
        "selection_policy": (
            "Development-only leave-one-trajectory-out CV selects global thresholds. "
            "The held-out coefficient seed family is disjoint. STLSQ and stability "
            "selection use RMS feature scaling. Stability retains features selected "
            "in at least 75% of the eight leave-one-trajectory-out fits."
        ),
        "limitations": (
            "Synthetic finite grammar; no production APEDP referee, PySR, or independent "
            "SINDy implementation is included. This model-selection study does not "
            "establish frontier-model superiority or general STEM discovery."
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
