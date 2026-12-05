"""Post-hoc forensic trace of APEDP ODE component decisions on held-out systems.

This diagnostic reuses the already-evaluated seed family. System IDs are selected
after observing integration results, so its outputs explain route behavior; they
are not a new confirmatory or blind benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from apedp_dyn.ode import route_in_force
from apedp_dyn.proposers.portfolio import FixedFormulasProposer
from scripts.benchmark_overmind_x_apedp_referee import (
    APEDP_HELDOUT_SEED,
    CONFIRMATION_SEED_OFFSET,
    FORWARD_TEST_SEED_OFFSET,
    TRAIN_TRAJECTORIES,
    candidate_formula,
    combine_window_rows,
    evaluate_law,
    fit_proposer,
)
from scripts.benchmark_overmind_x_model_selection_v3 import (
    DEV_SEED,
    SYSTEMS,
    rhs,
    simulate,
    system_coefficients,
    tune_threshold,
)


def relative_rhs_error(
    law: str | None,
    states: np.ndarray,
    coefficients: np.ndarray,
    component: int,
) -> float | None:
    """Evaluator-only RHS error on a supplied state set; never passed to APEDP."""
    if law is None or len(states) == 0:
        return None
    predicted = evaluate_law(law, states)
    expected = rhs(states, coefficients)[:, component]
    return float(
        np.linalg.norm(predicted - expected)
        / max(float(np.linalg.norm(expected)), 1e-12)
    )


def state_domain_summary(states: np.ndarray) -> dict[str, list[float]]:
    """Coordinate-wise range and standard deviation of an evaluation partition."""
    values = np.asarray(states, dtype=float)
    return {
        "minimum": np.min(values, axis=0).tolist(),
        "maximum": np.max(values, axis=0).tolist(),
        "standard_deviation": np.std(values, axis=0).tolist(),
    }


def measurement_noise_summary(law: str, dev: Any, pool: Any,
                             component: int) -> dict[str, Any]:
    """Compare fitted-derivative residual and estimated rate noise across partitions."""
    dev_prediction = evaluate_law(law, dev.states)
    pool_prediction = evaluate_law(law, pool.states)
    dev_residual = dev_prediction - dev.rates[:, component]
    pool_residual = pool_prediction - pool.rates[:, component]
    dev_rmse = float(np.sqrt(np.mean(dev_residual ** 2)))
    pool_rmse = float(np.sqrt(np.mean(pool_residual ** 2)))
    return {
        "training_residual_rmse": dev_rmse,
        "confirmation_residual_rmse": pool_rmse,
        "confirmation_to_training_residual_ratio": (
            pool_rmse / max(dev_rmse, 1e-15)
        ),
        "training_rate_sd": float(dev.rate_sd[component]),
        "confirmation_rate_sd": float(pool.rate_sd[component]),
        "training_fit_rms": float(dev.fit_rms[component]),
        "confirmation_fit_rms": float(pool.fit_rms[component]),
        "training_window_degree": int(dev.degree[component]),
        "confirmation_window_degree": int(pool.degree[component]),
        "training_window_count": int(len(dev.states)),
        "confirmation_window_count": int(len(pool.states)),
    }


def _contrast_trace(contrast: Any) -> dict[str, Any] | None:
    if contrast is None:
        return None
    return {
        "verdict": contrast.verdict,
        "survivor": contrast.survivor,
        "equivalent": list(contrast.equivalent),
        "eliminated": list(contrast.eliminated),
        "rows_read": int(contrast.rows_read),
        "survivor_fit": dict(contrast.survivor_fit),
    }


def _route_trace(found: Any, record: dict[str, Any]) -> dict[str, Any]:
    refined = found.result
    path = getattr(refined, "path", None)
    if path is None:
        path_trace: dict[str, Any] | None = None
    else:
        path_trace = {
            "action": path.action,
            "reported_law_before_refinement": path.law,
            "rejected_law": path.rejected_law,
            "found_by": path.found_by,
            "first_pass": dict(path.first_pass),
            "search": dict(path.search),
            "candidate_formulas": list(path.candidates),
            "adequacy": dict(path.adequacy),
            "rows_read": int(path.rows_read),
            "contrast": _contrast_trace(path.contrast),
        }
    return {
        "route_metadata": dict(record),
        "action": found.action,
        "reported_law": found.law,
        "tentative_law": found.tentative_law,
        "unpruned_law": found.unpruned_law,
        "precision_dropped_terms": list(found.precision_dropped),
        "prune_error": found.prune_error,
        "fit_guard_dropped": list(found.fit_guard_dropped),
        "refined_path": path_trace,
    }


def diagnose_system(
    system_id: int,
    method: str,
    threshold: float,
) -> dict[str, Any]:
    train_states, train_rates, _ = simulate(
        APEDP_HELDOUT_SEED,
        system_id,
        noisy=True,
        n_trajectories=TRAIN_TRAJECTORIES,
    )
    confirmation_states, _, _ = simulate(
        APEDP_HELDOUT_SEED,
        system_id,
        noisy=True,
        n_trajectories=4,
        initial_seed_offset=CONFIRMATION_SEED_OFFSET,
    )
    _, _, forward_clean = simulate(
        APEDP_HELDOUT_SEED,
        system_id,
        noisy=False,
        n_trajectories=4,
        initial_seed_offset=FORWARD_TEST_SEED_OFFSET,
    )
    dev_rows = combine_window_rows(train_states)
    confirmation_rows = combine_window_rows(confirmation_states)
    coefficients = system_coefficients(APEDP_HELDOUT_SEED, system_id)
    fitted, names, model_fit_calls = fit_proposer(
        train_states, train_rates, method, threshold
    )
    forward_states = np.concatenate(forward_clean)
    components = []

    for component in range(3):
        proposed = candidate_formula(fitted, names, component)
        found, record = route_in_force.discover_component(
            dev_rows,
            confirmation_rows,
            component,
            budget_seconds=0.0,
            seed=APEDP_HELDOUT_SEED + system_id * 31 + component,
            proposer=FixedFormulasProposer([proposed]),
        )
        accepted = found.law
        unpruned = found.unpruned_law
        components.append(
            {
                "component": component,
                "proposer_formula": proposed,
                "proposer_rhs_relative_error": {
                    "training_domain": relative_rhs_error(
                        proposed, dev_rows.states, coefficients, component
                    ),
                    "confirmation_domain": relative_rhs_error(
                        proposed, confirmation_rows.states, coefficients, component
                    ),
                    "forward_domain": relative_rhs_error(
                        proposed, forward_states, coefficients, component
                    ),
                },
                "measurement_noise": measurement_noise_summary(
                    proposed, dev_rows, confirmation_rows, component
                ),
                "accepted_rhs_relative_error": {
                    "training_domain": relative_rhs_error(
                        accepted, dev_rows.states, coefficients, component
                    ),
                    "confirmation_domain": relative_rhs_error(
                        accepted, confirmation_rows.states, coefficients, component
                    ),
                    "forward_domain": relative_rhs_error(
                        accepted, forward_states, coefficients, component
                    ),
                },
                "unpruned_rhs_relative_error": {
                    "training_domain": relative_rhs_error(
                        unpruned, dev_rows.states, coefficients, component
                    ),
                    "confirmation_domain": relative_rhs_error(
                        unpruned, confirmation_rows.states, coefficients, component
                    ),
                    "forward_domain": relative_rhs_error(
                        unpruned, forward_states, coefficients, component
                    ),
                },
                "route": _route_trace(found, record),
            }
        )

    return {
        "system": system_id,
        "method": method,
        "threshold": threshold,
        "candidate_fit_calls": model_fit_calls,
        "partitions": {
            "training": state_domain_summary(dev_rows.states),
            "confirmation": state_domain_summary(confirmation_rows.states),
            "forward": state_domain_summary(forward_states),
        },
        "components": components,
    }


def run(system_ids: list[int], methods: list[str]) -> dict[str, Any]:
    if not system_ids or any(i < 0 or i >= 12 for i in system_ids):
        raise ValueError("system IDs must be selected from the 12 held-out systems (0..11)")
    allowed = {"expanded_cv", "expanded_stability"}
    if not methods or not set(methods) <= allowed:
        raise ValueError(f"methods must be selected from {sorted(allowed)}")
    tuning = tune_threshold(DEV_SEED, SYSTEMS, expanded=True)
    threshold = float(tuning["selected_threshold"])
    return {
        "benchmark": "OVERMIND-X-APEDP-REFEREE-DIAGNOSTIC-005",
        "status": "POST_HOC_DIAGNOSTIC_NOT_CONFIRMATORY",
        "selection_note": (
            "System IDs were chosen after inspecting integration-004. These traces "
            "explain the existing held-out outcomes and are not independent evidence."
        ),
        "development": {
            "seed": DEV_SEED,
            "systems": SYSTEMS,
            "selected_expanded_threshold": threshold,
            "threshold_tuning": tuning,
        },
        "heldout_seed": APEDP_HELDOUT_SEED,
        "systems": [
            diagnose_system(system_id, method, threshold)
            for method in methods
            for system_id in system_ids
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", default="0,7,9")
    parser.add_argument("--methods", default="expanded_cv,expanded_stability")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    system_ids = [int(value) for value in args.systems.split(",") if value.strip()]
    methods = [value.strip() for value in args.methods.split(",") if value.strip()]
    result = run(system_ids, methods)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
