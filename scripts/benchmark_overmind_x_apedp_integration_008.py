"""Fresh-seed replication of v3 candidate generation through the APEDP referee.

This wrapper uses the already-tested integration path but evaluates a new,
previously unused held-out seed family. Thresholds are tuned only on the
existing development family; no held-out labels are used for tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from scipy.stats import beta as beta_distribution

from scripts.benchmark_overmind_x_apedp_referee import evaluate_method
from scripts.benchmark_overmind_x_model_selection_v3 import (
    DEV_SEED,
    SYSTEMS,
    tune_threshold,
)

BENCHMARK = "OVERMIND-X-APEDP-INTEGRATION-008"
HELDOUT_SEED = 20281205
HELDOUT_SYSTEMS = 24
MIN_COMPLETE_SYSTEMS = 8
MAX_COMPONENT_RHS_ERROR = 0.05
CONFIDENCE_LEVEL = 0.95
METHODS = ("expanded_cv", "expanded_stability")
KNOWN_SEEDS = {
    20261206,  # model-selection development family
    20270203,  # model-selection v3 held-out family
    20270317,  # integration-004 / post-hoc diagnostics family
    20280419,  # precision-aware contrast-007 held-out family
}


def clopper_pearson_interval(
    successes: int,
    trials: int,
    confidence: float = CONFIDENCE_LEVEL,
) -> tuple[float, float] | None:
    """Two-sided exact binomial interval; None means no independent trials."""
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if trials == 0:
        return None
    alpha = 1.0 - confidence
    lower = (
        0.0
        if successes == 0
        else float(beta_distribution.ppf(alpha / 2.0, successes, trials - successes + 1))
    )
    upper = (
        1.0
        if successes == trials
        else float(
            beta_distribution.ppf(
                1.0 - alpha / 2.0, successes + 1, trials - successes
            )
        )
    )
    return lower, upper


def summarize_method(raw: dict[str, Any], heldout_systems: int) -> dict[str, Any]:
    """Validate route accounting and add system-clustered false-promotion bounds."""
    per_system = raw.get("per_system")
    if not isinstance(per_system, list) or len(per_system) != heldout_systems:
        raise ValueError("per-system result count does not match held-out system count")

    system_ids = [row.get("system") for row in per_system]
    if system_ids != list(range(heldout_systems)):
        raise ValueError("per-system records are missing, duplicated, or out of order")

    invalid_hashes = []
    mismatched_hashes = []
    for row in per_system:
        formulas = row.get("candidate_formulas")
        digest = row.get("candidate_formula_sha256")
        valid_shape = (
            isinstance(formulas, list)
            and len(formulas) == 3
            and all(isinstance(formula, str) for formula in formulas)
            and isinstance(digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
        )
        if not valid_shape:
            invalid_hashes.append(row.get("system"))
            continue
        expected_digest = hashlib.sha256(
            "\n".join(formulas).encode("utf-8")
        ).hexdigest()
        if digest != expected_digest:
            mismatched_hashes.append(row.get("system"))
    if invalid_hashes:
        raise ValueError(f"invalid candidate formula digest for systems: {invalid_hashes}")
    if mismatched_hashes:
        raise ValueError(f"candidate formula digest mismatch for systems: {mismatched_hashes}")

    false_components = 0
    systems_with_false_components = 0
    for row in per_system:
        errors = row.get("component_rhs_errors", [])
        row_false = sum(
            1 for error in errors
            if isinstance(error, (int, float)) and float(error) > MAX_COMPONENT_RHS_ERROR
        )
        false_components += row_false
        systems_with_false_components += int(row_false > 0)

    reported_from_rows = sum(int(row.get("reported_components", 0)) for row in per_system)
    errors_from_rows = sum(len(row.get("component_rhs_errors", [])) for row in per_system)
    if reported_from_rows != int(raw["component_reported"]) or errors_from_rows != reported_from_rows:
        raise ValueError("per-system reported-component accounting is inconsistent")

    declared_false_components = int(
        raw["component_false_promotions_over_5pct_rhs_error"]
    )
    if false_components != declared_false_components:
        raise ValueError("aggregated and per-system component false-promotion counts differ")

    complete = int(raw["complete_systems"])
    passed = int(raw["system_forward_pass"])
    rejected = int(raw["system_forward_reject"])
    abstained = int(raw["system_forward_abstained"])
    if complete != passed + rejected:
        raise ValueError("complete-system count does not equal pass plus reject")
    if complete + abstained != heldout_systems:
        raise ValueError("complete and abstained systems do not sum to held-out total")

    ci = clopper_pearson_interval(systems_with_false_components, heldout_systems)
    result = dict(raw)
    result.pop("per_system", None)
    result.update(
        {
            "system_with_false_component_promotion": systems_with_false_components,
            "system_false_component_promotion_rate": (
                systems_with_false_components / heldout_systems
            ),
            "system_false_component_promotion_rate_95ci": (
                {"lower": ci[0], "upper": ci[1]} if ci is not None else None
            ),
            "complete_system_coverage": complete / heldout_systems,
            "candidate_formula_digests_valid": True,
            "per_system": per_system,
        }
    )
    return result


def method_gate(method: dict[str, Any], heldout_systems: int) -> dict[str, Any]:
    checks = {
        "zero_component_false_promotions": (
            method["component_false_promotions_over_5pct_rhs_error"] == 0
        ),
        "zero_systems_with_false_component_promotion": (
            method["system_with_false_component_promotion"] == 0
        ),
        "zero_complete_field_forward_rejects": method["system_forward_reject"] == 0,
        "minimum_complete_field_coverage": (
            method["complete_systems"] >= MIN_COMPLETE_SYSTEMS
        ),
        "all_heldout_systems_accounted_for": (
            method["complete_systems"] + method["system_forward_abstained"]
            == heldout_systems
        ),
        "candidate_formula_digests_valid": method["candidate_formula_digests_valid"],
    }
    return {"checks": checks, "pass": all(checks.values())}


def run(
    dev_systems: int = SYSTEMS,
    heldout_systems: int = HELDOUT_SYSTEMS,
) -> dict[str, Any]:
    if dev_systems < 8:
        raise ValueError("at least eight development systems are required")
    if heldout_systems < HELDOUT_SYSTEMS:
        raise ValueError(f"at least {HELDOUT_SYSTEMS} held-out systems are required")
    if HELDOUT_SEED in KNOWN_SEEDS or HELDOUT_SEED == DEV_SEED:
        raise RuntimeError("held-out seed collides with a previously used seed family")

    # Threshold selection touches only the pre-existing development family.
    tuning = tune_threshold(DEV_SEED, dev_systems, expanded=True)
    threshold = float(tuning["selected_threshold"])

    methods = []
    for method_name in METHODS:
        raw = evaluate_method(method_name, HELDOUT_SEED, heldout_systems, threshold)
        methods.append(summarize_method(raw, heldout_systems))

    gates = {method["method"]: method_gate(method, heldout_systems) for method in methods}
    overall_pass = all(gate["pass"] for gate in gates.values())
    return {
        "benchmark": BENCHMARK,
        "protocol_version": 1,
        "decision": "PASS" if overall_pass else "FAIL",
        "decision_rule": (
            "Both methods must have zero component false promotions above 5% RHS error, "
            "zero systems with a false component promotion, zero complete-field forward "
            "rejects, at least 8 complete fields, and valid formula digests."
        ),
        "development": {
            "seed": DEV_SEED,
            "systems": dev_systems,
            "threshold_tuning": tuning,
            "threshold_source": "expanded v3 leave-one-trajectory-out development-only tuning",
        },
        "heldout": {
            "seed": HELDOUT_SEED,
            "systems": heldout_systems,
            "minimum_complete_systems": MIN_COMPLETE_SYSTEMS,
            "training_trajectories_per_system": 8,
            "confirmation_trajectories_per_system": 4,
            "forward_test_trajectories_per_system": 4,
            "partitions_use_independent_initial_condition_seeds": True,
            "heldout_coefficients_are_disjoint_from_development_family": True,
        },
        "false_promotion": {
            "component_rhs_relative_error_threshold": MAX_COMPONENT_RHS_ERROR,
            "system_clustered_interval": "two-sided exact Clopper-Pearson 95% interval",
            "interpretation": (
                "The independent unit for the confidence interval is the held-out system, "
                "not the individual component. Zero observed false-promotion systems does "
                "not imply a zero population false-promotion rate."
            ),
        },
        "method_gates": gates,
        "methods": methods,
        "scope": (
            "Fresh-seed adjudication replication using v3 candidate generators and the "
            "existing APEDP route. Equations remain inside a known finite synthetic grammar. "
            "The candidate formulas are generated outside APEDP and supplied to its route; "
            "this is not out-of-grammar mechanism discovery or a frontier-model comparison."
        ),
        "production_route_changed": False,
        "frozen_specification_changed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-systems", type=int, default=SYSTEMS)
    parser.add_argument("--heldout-systems", type=int, default=HELDOUT_SYSTEMS)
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
