"""Development-tuned stability selection for nonlinear ODE equation discovery.

The development seed family is used only to choose the stability-selection
threshold/frequency. A distinct frozen seed family is evaluated once as the
blind test. The truth is available to the evaluator, never to the proposer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.benchmark_overmind_x_end_to_end import (
    DT, NOISE, SAMPLES, SYSTEMS, TRAJECTORIES, library, score_from_counts,
    stlsq, system_coefficients, trajectories, truth_support,
)

DEV_SEED = 20261206
BLIND_SEED = 20300117
DEV_SYSTEMS = 16
BLIND_SYSTEMS = 24
SUBSAMPLES = 40
FRACTION = 0.70
THRESHOLDS = (0.02, 0.04, 0.08, 0.12, 0.16)
FREQUENCIES = (0.55, 0.65, 0.75, 0.85)


def fit_stability(
    design: np.ndarray,
    target: np.ndarray,
    threshold: float,
    frequency: float,
    *,
    seed: int,
    n_subsamples: int = SUBSAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Select features by subsample inclusion frequency, then refit selected terms."""
    rng = np.random.default_rng(seed)
    n_rows, n_features = design.shape
    counts = np.zeros((n_features, target.shape[1]), dtype=np.int32)
    sample_size = max(20, int(FRACTION * n_rows))
    for _ in range(n_subsamples):
        rows = np.sort(rng.choice(n_rows, size=sample_size, replace=False))
        candidate = stlsq(design[rows], target[rows], threshold=threshold)
        counts += (np.abs(candidate) > 1e-12)
    frequencies = counts / float(n_subsamples)
    selected = frequencies >= frequency
    coefficients = np.zeros((n_features, target.shape[1]), dtype=float)
    for output in range(target.shape[1]):
        active = np.flatnonzero(selected[:, output])
        if active.size:
            coefficients[active, output] = np.linalg.lstsq(
                design[:, active], target[:, output], rcond=1e-10
            )[0]
    return coefficients, frequencies


def support_of(coefficients: np.ndarray, names: tuple[str, ...],
               expanded_names: tuple[str, ...]) -> np.ndarray:
    support = np.zeros((len(expanded_names), coefficients.shape[1]), dtype=bool)
    mapping = {name: index for index, name in enumerate(expanded_names)}
    for index, name in enumerate(names):
        support[mapping[name], :] = np.abs(coefficients[index, :]) > 1e-10
    return support


def system_data(seed: int, system_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    states, rates, clean = trajectories(seed, system_id, noisy=True)
    # Three independent trajectories are concatenated in fixed-sized blocks.
    states = states.reshape(TRAJECTORIES, SAMPLES, 3)
    rates = rates.reshape(TRAJECTORIES, SAMPLES, 3)
    clean = clean.reshape(TRAJECTORIES, SAMPLES, 3)
    return states[0], rates[0], states[1], rates[1], states[2]


def validation_rate(seed: int, system_id: int) -> np.ndarray:
    _, rates, _, _, _ = system_data(seed, system_id)
    return rates


def evaluate_system(seed: int, system_id: int, threshold: float,
                    frequency: float, *, blind: bool) -> dict[str, Any]:
    x1, dx1, x2, dx2, x3 = system_data(seed, system_id)
    train_x = np.concatenate([x1, x2])
    train_dx = np.concatenate([dx1, dx2])
    design, names = library(train_x, expanded=True)
    coefficients, inclusion = fit_stability(
        design, train_dx, threshold, frequency,
        seed=seed + 31_337 * system_id,
    )
    _, expanded_names = library(np.zeros((1, 3)), expanded=True)
    predicted_support = support_of(coefficients, names, expanded_names)
    truth, _ = system_coefficients(seed, system_id)
    true_support = truth_support((), expanded_names)
    metrics = score_from_counts(
        int(np.sum(predicted_support & true_support)),
        int(np.sum(predicted_support & ~true_support)),
        int(np.sum(~predicted_support & true_support)),
    )

    # The third observed trajectory is development validation only. Blind
    # reporting uses fresh initial conditions and never tunes on these values.
    if blind:
        held_x, held_dx, _ = trajectories(
            seed, system_id, noisy=False, initial_seed_offset=900_001
        )
    else:
        held_x = x3
        held_dx = validation_rate(seed, system_id).reshape(
            TRAJECTORIES, SAMPLES, 3
        )[2]
    held_design, _ = library(held_x, expanded=True)
    predicted = held_design @ coefficients
    rhs_error = float(np.linalg.norm(predicted - held_dx) /
                      max(np.linalg.norm(held_dx), 1e-12))
    return {
        **metrics,
        "heldout_rhs_relative_error": rhs_error,
        "selected_terms": int(np.sum(predicted_support)),
        "mean_selected_frequency": float(np.mean(inclusion[predicted_support]))
            if np.any(predicted_support) else 0.0,
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    tp = sum(int(round(r["precision"] * (r["true_terms"] if "true_terms" in r else 10))) for r in rows)
    # Aggregate structural metrics from explicit counts, retained per-system below.
    del tp
    return {
        "mean_precision": float(np.mean([r["precision"] for r in rows])),
        "mean_recall": float(np.mean([r["recall"] for r in rows])),
        "mean_f1": float(np.mean([r["f1"] for r in rows])),
        "mean_false_terms": float(np.mean([r["false_terms"] for r in rows])),
        "mean_missed_terms": float(np.mean([r["missed_terms"] for r in rows])),
        "mean_heldout_rhs_relative_error": float(np.mean([r["heldout_rhs_relative_error"] for r in rows])),
        "median_heldout_rhs_relative_error": float(np.median([r["heldout_rhs_relative_error"] for r in rows])),
        "mean_selected_terms": float(np.mean([r["selected_terms"] for r in rows])),
    }


def tune_development() -> tuple[float, float, list[dict[str, Any]]]:
    candidates = []
    for threshold in THRESHOLDS:
        for frequency in FREQUENCIES:
            rows = [
                evaluate_system(DEV_SEED, sid, threshold, frequency, blind=False)
                for sid in range(DEV_SYSTEMS)
            ]
            summary = aggregate(rows)
            candidates.append({
                "threshold": threshold, "frequency": frequency,
                **summary,
            })
    # Lexicographic selection: maximize mean structural F1, then minimize
    # false terms, then held-out RHS error. Blind data is not consulted.
    best = sorted(candidates, key=lambda r: (
        -r["mean_f1"], r["mean_false_terms"],
        r["mean_heldout_rhs_relative_error"]
    ))[0]
    return float(best["threshold"]), float(best["frequency"]), candidates


def run() -> dict[str, Any]:
    threshold, frequency, development_grid = tune_development()
    blind_rows = [
        evaluate_system(BLIND_SEED, sid, threshold, frequency, blind=True)
        for sid in range(BLIND_SYSTEMS)
    ]
    baseline_rows = []
    for sid in range(BLIND_SYSTEMS):
        x1, dx1, x2, dx2, _ = system_data(BLIND_SEED, sid)
        train_x = np.concatenate([x1, x2])
        train_dx = np.concatenate([dx1, dx2])
        design, names = library(train_x, expanded=True)
        coeff = stlsq(design, train_dx, threshold=0.08)
        _, expanded_names = library(np.zeros((1, 3)), expanded=True)
        predicted_support = support_of(coeff, names, expanded_names)
        true_support = truth_support((), expanded_names)
        metrics = score_from_counts(
            int(np.sum(predicted_support & true_support)),
            int(np.sum(predicted_support & ~true_support)),
            int(np.sum(~predicted_support & true_support)),
        )
        held_x, held_dx, _ = trajectories(
            BLIND_SEED, sid, noisy=False, initial_seed_offset=900_001
        )
        held_design, _ = library(held_x, expanded=True)
        metrics["heldout_rhs_relative_error"] = float(
            np.linalg.norm(held_design @ coeff - held_dx) /
            max(np.linalg.norm(held_dx), 1e-12)
        )
        metrics["selected_terms"] = int(np.sum(predicted_support))
        baseline_rows.append(metrics)
    return {
        "benchmark": "OVERMIND-X-SELECTION-002",
        "development_seed": DEV_SEED,
        "blind_seed": BLIND_SEED,
        "development_systems": DEV_SYSTEMS,
        "blind_systems": BLIND_SYSTEMS,
        "selection": "subsample stability selection; hyperparameters selected on development systems only",
        "subsamples_per_fit": SUBSAMPLES,
        "subsample_fraction": FRACTION,
        "chosen_threshold": threshold,
        "chosen_frequency": frequency,
        "development_grid": development_grid,
        "blind_results": {
            "fixed_STLSQ_threshold_0.08": aggregate(baseline_rows),
            "development_tuned_stability_selection": aggregate(blind_rows),
        },
        "blind_per_system": blind_rows,
        "limitations": [
            "Synthetic generator and feature grammar only.",
            "Development systems use known support for hyperparameter selection; blind seed family is not used for tuning.",
            "This compares selection algorithms, not the production APEDP referee, PySR, or an external SINDy package.",
            "No superiority claim about frontier models or general STEM discovery is supported.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
