"""APEDP route integration: adjudicate nonlinear candidates, then forward-test the assembled field.

Candidate thresholds are tuned on the development seed family only. Candidate
models are evaluated by the current APEDP ODE route on separate confirmation
trajectories. A second, untouched trajectory family is used for forward rollout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from apedp_dyn.ode import route_in_force
from apedp_dyn.ode.window_rows import WindowRows, window_rows
from apedp_dyn.proposers.portfolio import FixedFormulasProposer
from scripts.benchmark_overmind_x_model_selection_v3 import (
    DEV_SEED,
    DT,
    SAMPLES,
    SYSTEMS,
    TRAIN_TRAJECTORIES,
    library,
    map_coefficients,
    refit_support,
    rhs,
    simulate,
    stlsq,
    system_coefficients,
    truth_support,
    tune_threshold,
)

APEDP_HELDOUT_SEED = 20270317
FORWARD_TEST_SEED_OFFSET = 1_800_002
CONFIRMATION_SEED_OFFSET = 900_001
CONFIRMATION_TRAJECTORIES = 4
FORWARD_TEST_TRAJECTORIES = 4
WINDOW_SIZE = 20
MAX_COMPONENT_RHS_ERROR = 0.05
MIN_MEAN_FORWARD_R2 = 0.95
MIN_WORST_FORWARD_R2 = 0.85


def candidate_formula(coefficients: np.ndarray, names: tuple[str, ...],
                      component: int) -> str:
    """Render a fitted basis row as a candidate equation in APEDP's x0/x1/x2 names."""
    replacements = ((r"\bx\b", "x0"), (r"\by\b", "x1"), (r"\bz\b", "x2"))
    terms = []
    for index, name in enumerate(names):
        coefficient = float(coefficients[index, component])
        if abs(coefficient) <= 1e-12:
            continue
        # The feature library names interaction monomials without separators.
        # Word-boundary substitution alone leaves xy, xz and yz as undeclared
        # symbols in APEDP's x0/x1/x2 namespace.
        interaction_names = {"xy": "x0*x1", "xz": "x0*x2", "yz": "x1*x2"}
        expression = interaction_names.get(name, name)
        if name not in interaction_names:
            for pattern, replacement in replacements:
                expression = re.sub(pattern, replacement, expression)
        terms.append(f"({coefficient:.12g})*({expression})")
    return " + ".join(terms) if terms else "0"


def combine_window_rows(paths: np.ndarray) -> WindowRows:
    """Convert independent trajectories to disjoint, non-overlapping APEDP regression rows."""
    time_grid = np.linspace(0.0, DT * (SAMPLES - 1), SAMPLES)
    parts = [
        window_rows(time_grid, path, window=WINDOW_SIZE, max_degree=9)
        for path in paths
    ]
    return WindowRows(
        states=np.vstack([part.states for part in parts]),
        rates=np.vstack([part.rates for part in parts]),
        times=np.concatenate([part.times for part in parts]),
        degree=tuple(max(part.degree[index] for part in parts)
                     for index in range(paths.shape[2])),
        fit_rms=np.max(np.stack([part.fit_rms for part in parts]), axis=0),
        rate_sd=np.max(np.stack([part.rate_sd for part in parts]), axis=0),
    )


def fit_proposer(states: np.ndarray, rates: np.ndarray, method: str,
                 threshold: float) -> tuple[np.ndarray, tuple[str, ...], int]:
    flat_states, flat_rates = np.concatenate(states), np.concatenate(rates)
    design, names = library(flat_states, expanded=True)
    if method == "expanded_cv":
        return stlsq(design, flat_rates, threshold), names, 1
    fold_supports = []
    for omitted in range(TRAIN_TRAJECTORIES):
        fold_states = np.concatenate([
            block for index, block in enumerate(states) if index != omitted
        ])
        fold_rates = np.concatenate([
            block for index, block in enumerate(rates) if index != omitted
        ])
        fold_design, _ = library(fold_states, expanded=True)
        fitted = stlsq(fold_design, fold_rates, threshold)
        fold_supports.append(np.abs(fitted) > 1e-12)
    consensus = np.mean(np.stack(fold_supports), axis=0) >= 0.75
    return refit_support(design, flat_rates, consensus), names, TRAIN_TRAJECTORIES + 1


def evaluate_law(law: str, states: np.ndarray) -> np.ndarray:
    symbols = [sp.Symbol("x0"), sp.Symbol("x1"), sp.Symbol("x2")]
    local = {"x0": symbols[0], "x1": symbols[1], "x2": symbols[2],
             "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log}
    expression = sp.sympify(law, locals=local)
    function = sp.lambdify(symbols, expression, modules="numpy")
    values = np.asarray(function(*np.asarray(states, dtype=float).T), dtype=float)
    return np.broadcast_to(values, (len(states),)).astype(float, copy=False)


def r2_score(observed: np.ndarray, predicted: np.ndarray) -> float:
    residual = float(np.sum((observed - predicted) ** 2))
    total = float(np.sum((observed - np.mean(observed)) ** 2))
    if total <= 1e-18:
        return 1.0 if residual <= 1e-18 else float("-inf")
    return 1.0 - residual / total


def forward_audit(laws: list[str | None], clean_paths: np.ndarray) -> dict[str, Any]:
    """Integrate the complete APEDP-reported field on fresh initial conditions."""
    if any(law is None for law in laws):
        return {"verdict": "ABSTAINED_INCOMPLETE_FIELD", "mean_r2": None,
                "worst_r2": None, "stable": False, "trajectories_tested": 0}
    try:
        functions = []
        symbols = [sp.Symbol("x0"), sp.Symbol("x1"), sp.Symbol("x2")]
        local = {"x0": symbols[0], "x1": symbols[1], "x2": symbols[2],
                 "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log}
        for law in laws:
            expression = sp.sympify(str(law), locals=local)
            functions.append(sp.lambdify(symbols, expression, modules="numpy"))
    except (AttributeError, TypeError, ValueError, SyntaxError, sp.SympifyError) as exc:
        return {"verdict": "INVALID_REPORTED_EXPRESSION", "mean_r2": None,
                "worst_r2": None, "stable": False, "error": f"{type(exc).__name__}: {exc}"}

    time_grid = np.linspace(0.0, DT * (SAMPLES - 1), SAMPLES)
    state_scores = [[], [], []]
    all_scores = []
    for clean in clean_paths:
        def field(_time: float, state: np.ndarray) -> np.ndarray:
            return np.asarray([fn(*state) for fn in functions], dtype=float)

        try:
            solution = solve_ivp(
                field, (time_grid[0], time_grid[-1]), clean[0], t_eval=time_grid,
                rtol=1e-7, atol=1e-9,
            )
        except (FloatingPointError, OverflowError, TypeError, ValueError) as exc:
            return {"verdict": "UNSTABLE_FORWARD_SIMULATION", "mean_r2": None,
                    "worst_r2": None, "stable": False,
                    "error": f"{type(exc).__name__}: {exc}"}
        if (not solution.success or solution.y.shape[1] != len(time_grid)
                or not np.all(np.isfinite(solution.y))):
            return {"verdict": "UNSTABLE_FORWARD_SIMULATION", "mean_r2": None,
                    "worst_r2": None, "stable": False}
        predicted = solution.y.T
        for component in range(3):
            score = r2_score(clean[:, component], predicted[:, component])
            state_scores[component].append(score)
            all_scores.append(score)

    per_state = [float(np.mean(values)) for values in state_scores]
    mean_r2 = float(np.mean(all_scores))
    worst_r2 = float(np.min(all_scores))
    passed = mean_r2 >= MIN_MEAN_FORWARD_R2 and worst_r2 >= MIN_WORST_FORWARD_R2
    return {
        "verdict": "FORWARD_PASS" if passed else "FORWARD_REJECT",
        "mean_r2": mean_r2, "worst_r2": worst_r2,
        "per_state_mean_r2": per_state, "stable": True,
        "trajectories_tested": len(clean_paths),
        "thresholds": {"mean_r2": MIN_MEAN_FORWARD_R2, "worst_r2": MIN_WORST_FORWARD_R2},
    }


def evaluate_method(method: str, seed: int, n_systems: int,
                    threshold: float) -> dict[str, Any]:
    totals = {"tp": 0, "fp": 0, "fn": 0}
    component_reported = 0
    component_abstained = 0
    component_false_promotions = 0
    component_errors = []
    system_complete = 0
    forward_pass = 0
    forward_reject = 0
    forward_abstained = 0
    forward_r2 = []
    per_system = []
    started = time.perf_counter()
    fit_calls = 0

    for system_id in range(n_systems):
        train_states, train_rates, _ = simulate(
            seed, system_id, noisy=True, n_trajectories=TRAIN_TRAJECTORIES
        )
        confirmation_states, _, _ = simulate(
            seed, system_id, noisy=True, n_trajectories=CONFIRMATION_TRAJECTORIES,
            initial_seed_offset=CONFIRMATION_SEED_OFFSET,
        )
        _, _, forward_clean = simulate(
            seed, system_id, noisy=False, n_trajectories=FORWARD_TEST_TRAJECTORIES,
            initial_seed_offset=FORWARD_TEST_SEED_OFFSET,
        )
        fitted, names, model_fit_calls = fit_proposer(
            train_states, train_rates, method, threshold
        )
        candidate_formulas = [
            candidate_formula(fitted, names, component)
            for component in range(3)
        ]
        candidate_formula_sha256 = hashlib.sha256(
            "\n".join(candidate_formulas).encode("utf-8")
        ).hexdigest()
        fit_calls += model_fit_calls
        dev_rows = combine_window_rows(train_states)
        pool_rows = combine_window_rows(confirmation_states)
        laws: list[str | None] = []
        actions = []
        system_component_errors = []
        for component in range(3):
            formula = candidate_formulas[component]
            found, _record = route_in_force.discover_component(
                dev_rows, pool_rows, component,
                budget_seconds=0.0, seed=seed + system_id * 31 + component,
                proposer=FixedFormulasProposer([formula]),
            )
            actions.append(found.action)
            law = found.law
            laws.append(law)
            if law is None:
                component_abstained += 1
                continue
            component_reported += 1
            predicted_rates = evaluate_law(law, np.concatenate(forward_clean))
            true_coefficients = system_coefficients(seed, system_id)
            true_rates = np.concatenate([
                rhs(path, true_coefficients)[:, component] for path in forward_clean
            ])
            relative_error = float(np.linalg.norm(predicted_rates - true_rates) /
                                   max(np.linalg.norm(true_rates), 1e-12))
            component_errors.append(relative_error)
            system_component_errors.append(relative_error)
            if relative_error > MAX_COMPONENT_RHS_ERROR:
                component_false_promotions += 1

        audit = forward_audit(laws, forward_clean)
        if audit["verdict"] == "ABSTAINED_INCOMPLETE_FIELD":
            forward_abstained += 1
        else:
            system_complete += 1
            if audit["verdict"] == "FORWARD_PASS":
                forward_pass += 1
            else:
                forward_reject += 1
            if audit["mean_r2"] is not None:
                forward_r2.append(audit["mean_r2"])

        # Evaluator-only structural scoring of the pre-adjudication proposer.
        _, expanded_names = library(np.zeros((1, 3)), True)
        true_support = truth_support(expanded_names)
        mapped = map_coefficients(fitted, names, expanded_names)
        support = np.abs(mapped) > 1e-12
        tp = int(np.sum(support & true_support))
        fp = int(np.sum(support & ~true_support))
        fn = int(np.sum(~support & true_support))
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        per_system.append({
            "system": system_id,
            "candidate_formulas": candidate_formulas,
            "candidate_formula_sha256": candidate_formula_sha256,
            "component_actions": actions,
            "reported_components": sum(law is not None for law in laws),
            "component_rhs_errors": system_component_errors,
            "forward_audit": audit, "candidate_tp": tp, "candidate_fp": fp,
            "candidate_fn": fn,
        })

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "method": method, "threshold": threshold,
        "candidate_precision": precision, "candidate_recall": recall,
        "candidate_f1": 2 * precision * recall / max(precision + recall, 1e-15),
        "candidate_false_terms": fp, "candidate_missed_terms": fn,
        "component_reported": component_reported,
        "component_abstained": component_abstained,
        "component_false_promotions_over_5pct_rhs_error": component_false_promotions,
        "component_false_promotion_rate": (
            component_false_promotions / max(component_reported, 1)
        ),
        "mean_reported_component_rhs_relative_error": (
            float(np.mean(component_errors)) if component_errors else None
        ),
        "complete_systems": system_complete,
        "system_forward_pass": forward_pass,
        "system_forward_reject": forward_reject,
        "system_forward_abstained": forward_abstained,
        "mean_forward_r2_on_complete_systems": (
            float(np.mean(forward_r2)) if forward_r2 else None
        ),
        "fit_calls": fit_calls,
        "elapsed_seconds": float(time.perf_counter() - started),
        "per_system": per_system,
    }


def run(dev_systems: int = SYSTEMS, heldout_systems: int = 12) -> dict[str, Any]:
    if dev_systems < 8 or heldout_systems < 1:
        raise ValueError("at least eight development systems and one held-out system are required")
    expanded_tuning = tune_threshold(DEV_SEED, dev_systems, expanded=True)
    threshold = float(expanded_tuning["selected_threshold"])
    methods = [
        evaluate_method("expanded_cv", APEDP_HELDOUT_SEED, heldout_systems, threshold),
        evaluate_method("expanded_stability", APEDP_HELDOUT_SEED, heldout_systems, threshold),
    ]
    return {
        "benchmark": "OVERMIND-X-APEDP-REFEREE-INTEGRATION-004",
        "development": {
            "seed": DEV_SEED, "systems": dev_systems,
            "expanded_threshold_tuning": expanded_tuning,
        },
        "heldout": {
            "seed": APEDP_HELDOUT_SEED, "systems": heldout_systems,
            "training_trajectories": TRAIN_TRAJECTORIES,
            "confirmation_trajectories": CONFIRMATION_TRAJECTORIES,
            "forward_test_trajectories": FORWARD_TEST_TRAJECTORIES,
            "samples_per_trajectory": SAMPLES,
            "observation_noise_sd": 0.001,
        },
        "applied_route": (
            "Current APEDP route_in_force (second_engine): fixed candidate from the "
            "nonlinear proposer plus APEDP sparse polynomial candidate generation, "
            "fit guard, contrast confirmation and precision pruning. No PySR member "
            "is invoked; the fixed formula is the proposer under test."
        ),
        "forward_audit": {
            "mean_r2_minimum": MIN_MEAN_FORWARD_R2,
            "worst_state_r2_minimum": MIN_WORST_FORWARD_R2,
            "uses_separate_initial_conditions": True,
        },
        "false_promotion_definition": (
            "A reported component law with >5% relative RHS error on the untouched "
            "forward-test trajectories; system-level promotion additionally requires "
            "all three component laws and forward rollout mean R2 >=0.95 and worst-state R2 >=0.85."
        ),
        "methods": methods,
        "limitations": (
            "Finite synthetic equation family with known feature grammar. The APEDP route "
            "is tested with externally generated candidate formulas, not its own PySR search. "
            "This is not an out-of-grammar or frontier-model comparison."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-systems", type=int, default=SYSTEMS)
    parser.add_argument("--heldout-systems", type=int, default=12)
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
