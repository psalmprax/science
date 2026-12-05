"""End-to-end, held-out 3-state ODE discovery benchmark.

The generator retains exact equations; the learner receives only noisy state
trajectories. Polynomial-only sparse regression is the matched baseline. The
expanded-basis proposer adds trigonometric and rational terms, then applies
thresholded least squares. This is a finite benchmark, not a universal claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

SEED = 20261206
SYSTEMS = 24
TRAJECTORIES = 3
SAMPLES = 501
DT = 0.02
NOISE = 0.001
THRESHOLD = 0.08
NAMES = ("x", "y", "z")
POLY_NAMES = ("1", "x", "y", "z", "x^2", "xy", "xz", "y^2", "yz", "z^2")
EXTRA_NAMES = ("sin(x)", "sin(y)", "sin(z)", "cos(x)", "cos(y)", "cos(z)",
               "x/(1+y^2)", "y/(1+z^2)", "z/(1+x^2)")


def library(states: np.ndarray, expanded: bool) -> tuple[np.ndarray, tuple[str, ...]]:
    x, y, z = np.asarray(states, dtype=float).T
    columns = [np.ones_like(x), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z]
    names = list(POLY_NAMES)
    if expanded:
        columns += [np.sin(x), np.sin(y), np.sin(z), np.cos(x), np.cos(y), np.cos(z),
                    x/(1+y*y), y/(1+z*z), z/(1+x*x)]
        names += list(EXTRA_NAMES)
    return np.column_stack(columns), tuple(names)


def system_coefficients(seed: int, system_id: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """Draw a three-equation system with mixed polynomial/trig/rational structure."""
    rng = np.random.default_rng(seed + 1009 * system_id)
    # Columns: [x,y,z,xz,sin(z), y/(1+z²), sin(x), x/(1+y²), xy]
    names = ("x", "y", "z", "xz", "sin(z)", "y/(1+z^2)",
             "sin(x)", "x/(1+y^2)", "xy")
    coefficients = np.zeros((3, len(names)))
    coefficients[0, [0, 1, 4]] = [-rng.uniform(.25,.55), rng.uniform(.08,.18), rng.uniform(.06,.14)]
    coefficients[1, [1, 3, 5]] = [-rng.uniform(.2,.5), rng.uniform(.04,.10), rng.uniform(.05,.12)]
    coefficients[2, [2, 6, 7, 8]] = [-rng.uniform(.2,.45), rng.uniform(.04,.10), rng.uniform(.04,.09), rng.uniform(.03,.08)]
    return coefficients, names


def rhs(states: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(states, dtype=float).T
    terms = np.column_stack([x, y, z, x*z, np.sin(z), y/(1+z*z),
                             np.sin(x), x/(1+y*y), x*y])
    return terms @ coefficients.T


def trajectories(
    seed: int, system_id: int, noisy: bool, *, initial_seed_offset: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one fixed system; offset only the initial conditions for held-out paths."""
    coefficients, _ = system_coefficients(seed, system_id)
    t = np.linspace(0.0, DT * (SAMPLES - 1), SAMPLES)
    rng = np.random.default_rng(seed + 77_777 * system_id + initial_seed_offset)
    initial = rng.uniform(-0.7, 0.7, size=(TRAJECTORIES, 3))
    observed, derivatives, clean = [], [], []
    for x0 in initial:
        solution = solve_ivp(lambda _t, state: rhs(state[None, :], coefficients)[0],
                             (t[0], t[-1]), x0, t_eval=t, rtol=1e-9, atol=1e-11)
        if not solution.success or not np.all(np.isfinite(solution.y)):
            raise RuntimeError(f"integration failed for system {system_id}")
        truth = solution.y.T
        measured = truth + (rng.normal(0.0, NOISE, truth.shape) if noisy else 0.0)
        # Differentiate only the observations; the hidden RHS is never supplied to the learner.
        derivative = savgol_filter(measured, 31, 3, deriv=1, delta=DT, axis=0)
        observed.append(measured)
        derivatives.append(derivative)
        clean.append(truth)
    return np.concatenate(observed), np.concatenate(derivatives), np.concatenate(clean)


def stlsq(design: np.ndarray, target: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Sequential thresholded least squares with column normalization."""
    scale = np.linalg.norm(design, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    normalized = design / scale
    coefficients = np.linalg.lstsq(normalized, target, rcond=1e-10)[0]
    for _ in range(12):
        small = np.abs(coefficients) < threshold
        coefficients[small] = 0.0
        for output in range(target.shape[1]):
            active = np.flatnonzero(coefficients[:, output])
            if len(active):
                coefficients[active, output] = np.linalg.lstsq(
                    normalized[:, active], target[:, output], rcond=1e-10
                )[0]
    return coefficients / scale[:, None]


def truth_support(names: tuple[str, ...], expanded_names: tuple[str, ...]) -> np.ndarray:
    support = np.zeros((len(expanded_names), 3), dtype=bool)
    mapping = {name: i for i, name in enumerate(expanded_names)}
    for output, terms in enumerate((("x", "y", "sin(z)"),
                                    ("y", "xz", "y/(1+z^2)"),
                                    ("z", "sin(x)", "x/(1+y^2)", "xy"))):
        for term in terms:
            support[mapping[term], output] = True
    return support


def score(support: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(support & truth))
    fp = int(np.sum(support & ~truth))
    fn = int(np.sum(~support & truth))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"precision": precision, "recall": recall,
            "f1": 2*precision*recall/max(precision+recall, 1e-15),
            "false_terms": float(fp), "missed_terms": float(fn)}


def run(seed: int = SEED, n_systems: int = SYSTEMS) -> dict[str, Any]:
    if n_systems < 8:
        raise ValueError("at least eight independently seeded systems are required")
    _, expanded_names = library(np.zeros((1, 3)), True)
    truth = truth_support((), expanded_names)
    aggregate = {
        "polynomial": {"tp": 0, "fp": 0, "fn": 0, "forecast_errors": []},
        "expanded": {"tp": 0, "fp": 0, "fn": 0, "forecast_errors": []},
    }
    per_system = []
    for system_id in range(n_systems):
        states, rates, clean = trajectories(seed, system_id, noisy=True)
        train_design, poly_names = library(states, False)
        expanded_design, _ = library(states, True)
        models = {
            "polynomial": (stlsq(train_design, rates), poly_names),
            "expanded": (stlsq(expanded_design, rates), expanded_names),
        }
        row = {"system": system_id}
        for label, (coeff, names) in models.items():
            support = np.zeros_like(truth)
            index = {name: i for i, name in enumerate(expanded_names)}
            for j, name in enumerate(names):
                support[index[name], :] = np.abs(coeff[j, :]) > 1e-10
            # Ground truth has fixed support; coefficient threshold is applied by the proposer.
            stats = score(support, truth)
            agg = aggregate[label]
            agg["tp"] += int(np.sum(support & truth))
            agg["fp"] += int(np.sum(support & ~truth))
            agg["fn"] += int(np.sum(~support & truth))
            # One-step derivative prediction on held-out trajectory states, not training rows.
            held_states, held_rates, _ = trajectories(
                seed, system_id, noisy=False, initial_seed_offset=900_001
            )
            held_design, _ = library(held_states, label == "expanded")
            prediction = held_design @ coeff
            relative_error = float(np.linalg.norm(prediction-held_rates) /
                                   max(np.linalg.norm(held_rates), 1e-12))
            agg["forecast_errors"].append(relative_error)
            row[label] = {**stats, "heldout_rhs_relative_error": relative_error,
                          "selected_terms": int(np.sum(support))}
        per_system.append(row)
    results = {}
    for label, agg in aggregate.items():
        stats = score_from_counts(agg["tp"], agg["fp"], agg["fn"])
        errors = np.asarray(agg["forecast_errors"], dtype=float)
        results[label] = {**stats, "mean_heldout_rhs_relative_error": float(np.mean(errors)),
                          "median_heldout_rhs_relative_error": float(np.median(errors))}
    return {
        "benchmark": "OVERMIND-X-END-TO-END-ODE-001",
        "seed": seed,
        "systems": n_systems,
        "trajectories_per_system": TRAJECTORIES,
        "samples_per_trajectory": SAMPLES,
        "observation_noise_sd": NOISE,
        "learner_inputs": "noisy state trajectories only; no true RHS, coefficients, or candidate list",
        "methods": ["polynomial STLSQ baseline", "expanded polynomial+trigonometric+rational STLSQ proposer"],
        "results": results,
        "per_system": per_system,
        "scope": ("Synthetic finite-grammar benchmark. The expanded method is not the APEDP referee "
                  "and this result alone cannot establish general scientific discovery capability."),
    }


def score_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"precision": precision, "recall": recall,
            "f1": 2*precision*recall/max(precision+recall, 1e-15),
            "false_terms": float(fp), "missed_terms": float(fn)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--systems", type=int, default=SYSTEMS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.seed, args.systems)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
