"""Fresh-seed full-route evaluation of a confirmation-precision floor for APEDP.

Baseline and treatment receive the same generated candidate formulas and the
same trajectories. The only intervention is a lower bound on the absolute
measurement-noise scale used by contrast confirmation, taken from the
confirmation WindowRows rate_sd. The normal route, adequacy check, pruning and
forward audit run in both arms. No production APEDP file is changed.
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from apedp_dyn.discovery_l2 import contrast_confirmation as cc
from apedp_dyn.ode import route_in_force
from scripts import benchmark_overmind_x_apedp_referee as integration
from scripts.benchmark_overmind_x_model_selection_v3 import (
    DEV_SEED,
    SYSTEMS,
    tune_threshold,
)

PROTOCOL = "PREREG-OVERMIND-X-PRECISION-AWARE-CONTRAST-007"
HELDOUT_SEED = 20280419
HELDOUT_SYSTEMS = 24
FAMILY_WISE_ALPHA = 0.05
METHOD_ALPHA = FAMILY_WISE_ALPHA / 2.0
FALSE_PROMOTION_LIMIT = 0.05


@contextmanager
def precision_floor_route() -> Iterator[dict[str, Any]]:
    """Temporarily floor each contrast candidate's noise scale at confirmation rate_sd.

    The floor is computed from the confirmation partition's local-polynomial
    residuals and derivative functional, not from the measured RHS values
    returned by the contrast measurement callback. The candidate, its fitted
    coefficients, its basis and its development data are unchanged.

    This context manager wraps the route entry point only for one serial
    evaluation. Both patched functions are restored even if adjudication raises.
    """
    original_discover = route_in_force.discover_component
    stats: dict[str, Any] = {
        "components_entered": 0,
        "noise_scale_evaluations": 0,
        "noise_scales_floored": 0,
        "floors": [],
        "largest_scale_multiplier": 1.0,
    }

    def discover_with_precision_floor(
        dev: Any,
        pool: Any,
        component: int,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        original_noise_scale = cc.noise_scale
        precision = float(pool.rate_sd[component])
        if not np.isfinite(precision) or precision < 0:
            raise ValueError("confirmation rate_sd must be finite and non-negative")
        stats["components_entered"] += 1
        stats["floors"].append(precision)

        def noise_scale_with_floor(candidate: Any, noise: str) -> float:
            if noise != "absolute":
                raise ValueError(
                    "the preregistered precision-floor route expects absolute ODE noise"
                )
            before = float(original_noise_scale(candidate, noise))
            after = max(before, precision)
            stats["noise_scale_evaluations"] += 1
            if after > before:
                stats["noise_scales_floored"] += 1
            stats["largest_scale_multiplier"] = max(
                float(stats["largest_scale_multiplier"]),
                after / max(before, 1e-300),
            )
            return after

        cc.noise_scale = noise_scale_with_floor
        try:
            return original_discover(dev, pool, component, *args, **kwargs)
        finally:
            cc.noise_scale = original_noise_scale

    route_in_force.discover_component = discover_with_precision_floor
    try:
        yield stats
    finally:
        route_in_force.discover_component = original_discover


def _forward_passes(method_result: dict[str, Any]) -> list[bool]:
    return [
        item["forward_audit"]["verdict"] == "FORWARD_PASS"
        for item in method_result["per_system"]
    ]


def _component_false_promotions(system_result: dict[str, Any]) -> int:
    return sum(
        float(error) > FALSE_PROMOTION_LIMIT
        for error in system_result["component_rhs_errors"]
    )


def paired_primary_analysis(
    baseline: dict[str, Any],
    treatment: dict[str, Any],
) -> dict[str, Any]:
    """Paired system-level forward-pass comparison and preregistered decision."""
    baseline_pass = _forward_passes(baseline)
    treatment_pass = _forward_passes(treatment)
    if len(baseline_pass) != HELDOUT_SYSTEMS or len(treatment_pass) != HELDOUT_SYSTEMS:
        raise ValueError("the primary endpoint requires all 24 held-out systems")
    wins = sum(t and not b for b, t in zip(baseline_pass, treatment_pass, strict=True))
    losses = sum(b and not t for b, t in zip(baseline_pass, treatment_pass, strict=True))
    ties = HELDOUT_SYSTEMS - wins - losses
    p_value = (
        float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue)
        if wins + losses
        else 1.0
    )

    baseline_false = int(
        baseline["component_false_promotions_over_5pct_rhs_error"]
    )
    treatment_false = int(
        treatment["component_false_promotions_over_5pct_rhs_error"]
    )
    baseline_rejects = int(baseline["system_forward_reject"])
    treatment_rejects = int(treatment["system_forward_reject"])
    baseline_complete = int(baseline["complete_systems"])
    treatment_complete = int(treatment["complete_systems"])
    statistically_better = wins > losses and p_value < METHOD_ALPHA
    safety_constraints = (
        treatment_false <= baseline_false
        and treatment_rejects <= baseline_rejects
        and treatment_complete >= baseline_complete
    )
    return {
        "endpoint": "complete_system_forward_pass",
        "baseline_forward_passes": sum(baseline_pass),
        "precision_floor_forward_passes": sum(treatment_pass),
        "paired_system_wins": wins,
        "paired_system_losses": losses,
        "paired_system_ties": ties,
        "one_sided_exact_sign_test_p": p_value,
        "method_alpha_bonferroni": METHOD_ALPHA,
        "baseline_component_false_promotions": baseline_false,
        "precision_floor_component_false_promotions": treatment_false,
        "baseline_forward_rejects": baseline_rejects,
        "precision_floor_forward_rejects": treatment_rejects,
        "baseline_complete_systems": baseline_complete,
        "precision_floor_complete_systems": treatment_complete,
        "statistical_primary_criterion_passed": statistically_better,
        "safety_constraints_passed": safety_constraints,
        "primary_pass": statistically_better and safety_constraints,
    }


def _assert_same_candidate_generation(
    baseline: dict[str, Any],
    treatment: dict[str, Any],
) -> None:
    """Fail loudly if the paired arms did not receive identical generated candidates."""
    aggregate_keys = (
        "candidate_precision",
        "candidate_recall",
        "candidate_f1",
        "candidate_false_terms",
        "candidate_missed_terms",
    )
    for key in aggregate_keys:
        if baseline[key] != treatment[key]:
            raise RuntimeError(f"paired candidate-generation mismatch for {key}")
    for base_system, treated_system in zip(
        baseline["per_system"], treatment["per_system"], strict=True
    ):
        if base_system["candidate_formula_sha256"] != treated_system["candidate_formula_sha256"]:
            raise RuntimeError(
                f"system {base_system['system']} candidate formulas differ between paired arms"
            )
        if base_system["candidate_formulas"] != treated_system["candidate_formulas"]:
            raise RuntimeError(
                f"system {base_system['system']} candidate formulas are not identical"
            )
        for key in ("candidate_tp", "candidate_fp", "candidate_fn"):
            if base_system[key] != treated_system[key]:
                raise RuntimeError(
                    f"system {base_system['system']} candidate mismatch for {key}"
                )


def evaluate_paired_method(method: str, threshold: float) -> dict[str, Any]:
    """Run baseline and precision-floor arms on the same fresh held-out family."""
    started = time.perf_counter()
    baseline = integration.evaluate_method(
        method, HELDOUT_SEED, HELDOUT_SYSTEMS, threshold
    )
    with precision_floor_route() as calibration:
        treatment = integration.evaluate_method(
            method, HELDOUT_SEED, HELDOUT_SYSTEMS, threshold
        )
    _assert_same_candidate_generation(baseline, treatment)
    primary = paired_primary_analysis(baseline, treatment)

    per_system = []
    for base_system, treated_system in zip(
        baseline["per_system"], treatment["per_system"], strict=True
    ):
        baseline_pass = (
            base_system["forward_audit"]["verdict"] == "FORWARD_PASS"
        )
        treatment_pass = (
            treated_system["forward_audit"]["verdict"] == "FORWARD_PASS"
        )
        per_system.append({
            "system": base_system["system"],
            "baseline_reported_components": base_system["reported_components"],
            "precision_floor_reported_components": treated_system["reported_components"],
            "baseline_component_false_promotions": _component_false_promotions(
                base_system
            ),
            "precision_floor_component_false_promotions": (
                _component_false_promotions(treated_system)
            ),
            "baseline_forward_verdict": base_system["forward_audit"]["verdict"],
            "precision_floor_forward_verdict": (
                treated_system["forward_audit"]["verdict"]
            ),
            "paired_forward_pass": {
                "baseline": baseline_pass,
                "precision_floor": treatment_pass,
            },
        })

    return {
        "method": method,
        "threshold": threshold,
        "primary_analysis": primary,
        "baseline": baseline,
        "precision_floor": treatment,
        "precision_floor_calibration": calibration,
        "per_system_paired_outcomes": per_system,
        "elapsed_seconds_both_arms": float(time.perf_counter() - started),
    }


def run() -> dict[str, Any]:
    """Run the preregistered 24-system paired comparison."""
    started = time.perf_counter()
    threshold_tuning = tune_threshold(DEV_SEED, SYSTEMS, expanded=True)
    threshold = float(threshold_tuning["selected_threshold"])
    methods = [
        evaluate_paired_method("expanded_cv", threshold),
        evaluate_paired_method("expanded_stability", threshold),
    ]
    method_passes = [item["primary_analysis"]["primary_pass"] for item in methods]
    overall_pass = all(method_passes)
    return {
        "benchmark": "OVERMIND-X-PRECISION-AWARE-CONTRAST-007",
        "protocol": PROTOCOL,
        "decision": {
            "overall_primary_pass": overall_pass,
            "rule": (
                "Both candidate-generation methods must show a Bonferroni-adjusted "
                "paired increase in complete-system forward passes, with no increase "
                "in component false promotions or forward rejects and no loss of "
                "complete systems."
            ),
            "method_primary_passes": {
                item["method"]: item["primary_analysis"]["primary_pass"]
                for item in methods
            },
        },
        "development": {
            "seed": DEV_SEED,
            "systems": SYSTEMS,
            "threshold_tuning": threshold_tuning,
        },
        "heldout": {
            "seed": HELDOUT_SEED,
            "systems": HELDOUT_SYSTEMS,
            "training_trajectories": integration.TRAIN_TRAJECTORIES,
            "confirmation_trajectories": integration.CONFIRMATION_TRAJECTORIES,
            "forward_test_trajectories": integration.FORWARD_TEST_TRAJECTORIES,
            "samples_per_trajectory": integration.SAMPLES,
            "initial_condition_range": [-4.0, 4.0],
            "observation_noise_sd": 0.001,
            "seed_family_status": (
                "Fresh coefficient seed family not used in prior OVERMIND-X "
                "or APEDP integration evaluations."
            ),
        },
        "intervention": {
            "baseline": "Unmodified APEDP route and contrast noise_scale",
            "treatment": (
                "During each component adjudication, contrast noise_scale is "
                "floored at confirmation WindowRows.rate_sd. Candidate fits, "
                "coefficients, equations, pool states, selected measurement "
                "rows and all subsequent route gates are unchanged."
            ),
            "uses_confirmation_rhs_targets_to_set_floor": False,
            "production_route_modified": False,
        },
        "primary_endpoint": (
            "Per held-out system: all three APEDP component laws are reported "
            "and the assembled field passes the untouched forward integration "
            "test (mean state R2 >= 0.95 and worst-state R2 >= 0.85)."
        ),
        "secondary_safety_endpoints": {
            "component_false_promotion": (
                "Reported component law with >5% relative RHS error on "
                "untouched forward trajectories."
            ),
            "requirements": [
                "No increase in component false promotions versus baseline.",
                "No increase in complete-system forward rejects.",
                "No decrease in complete systems.",
            ],
            "paired_component_coverage": (
                "Report component report/abstention totals and paired per-system "
                "counts; descriptive only."
            ),
        },
        "family_wise_alpha": FAMILY_WISE_ALPHA,
        "per_method_alpha": METHOD_ALPHA,
        "methods": methods,
        "elapsed_seconds": float(time.perf_counter() - started),
        "limitations": (
            "Finite synthetic equation family with a known feature grammar. "
            "Candidate equations are generated by the same expanded STLSQ "
            "methods in both paired arms; this does not evaluate APEDP's own "
            "PySR search, out-of-grammar mechanism discovery, or frontier-model "
            "superiority. This is one fresh synthetic seed family, not a "
            "universal calibration guarantee."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
