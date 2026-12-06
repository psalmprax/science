#!/usr/bin/env python3
"""Frozen QED-004 blind comparison of equation-discovery proposers.

The evaluator retains the full DiscoveryTask. Every proposer receives only a
DevelopmentOnlyTask DTO. The hidden support, coefficients and holdout arrays are
used only after the proposer returns, inside the evaluator's oracle/adjudicator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apedp_dyn.qed.arms import run_arm  # noqa: E402
from apedp_dyn.qed.blind import DevelopmentOnlyTask  # noqa: E402
from apedp_dyn.qed.library import oscillator_library  # noqa: E402
from apedp_dyn.qed.records import oracle_sweep  # noqa: E402
from apedp_dyn.qed.referee import VALID, adjudicate  # noqa: E402
from apedp_dyn.qed.tasks import DiscoveryTask  # noqa: E402
from apedp_mmlm.classical_rff_qed import RandomFourierTrajectoryEquationProposer  # noqa: E402
from apedp_mmlm.differentiable_qed import (  # noqa: E402
    DifferentiableQuantumTrajectoryEquationProposer,
)
from apedp_mmlm.quantum_discovery import (  # noqa: E402
    MMLMQEDProposer,
    MMLMQEDProposerV2,
    MMLMQEDProposerV3,
)

RECORD = "qed_004_unified_blind_comparison"
SCHEMA = "apedp.qed.unified-blind/1"
DATA_SEED_BASE = 20401207
SEARCH_SEEDS = (101, 202)
NOISE = 0.0015
DT = 0.015
STEPS = 240
SAVGOL_WINDOW = 21
SAVGOL_POLYORDER = 3
PENALTY_FRACTION = 0.00015
OBJECTIVE_FIT_BUDGET = 64
BOOTSTRAP_SAMPLES = 200
STABILITY_REPLICATES = 16
TRAJECTORY_COUNT = 4
DQC_CONFIG = {
    "n_qubits": 3,
    "depth": 2,
    "fit_steps": 16,
    "batch_size": 32,
    "learning_rate": 0.04,
}
RFF_CONFIG = {"n_features": 7, "gamma": 0.75, "ridge": 1e-4}
DQC_TRAINABLE_PARAMETERS = DQC_CONFIG["n_qubits"] * DQC_CONFIG["depth"] + 2
RFF_TRAINABLE_PARAMETERS = RFF_CONFIG["n_features"] + 1

# New initial conditions and coefficients: these are not the QED-002 / QED-003
# development and holdout trajectories. All terms remain inside the declared
# ten-term library; this is a controlled in-grammar discovery comparison.
DEV_IC = ((1.85, -0.55), (-1.95, 1.05), (0.62, 1.72), (-1.45, -1.18))
HOLD_IC = ((1.18, 1.65), (-2.25, -0.42), (0.28, -1.82))
FAMILIES: dict[str, tuple[tuple[tuple[str, float], ...], ...]] = {
    "harmonic": (
        (("x", -1.22), ("v", -0.19)),
        (("x", -1.48), ("v", -0.14)),
        (("x", -0.91), ("v", -0.23)),
    ),
    "duffing": (
        (("x", -1.08), ("v", -0.16), ("x^3", -0.082)),
        (("x", -1.37), ("v", -0.13), ("x^3", -0.061)),
        (("x", -0.96), ("v", -0.21), ("x^3", -0.095)),
    ),
    "pendulum": (
        (("sin(x)", -1.19), ("v", -0.17)),
        (("sin(x)", -1.43), ("v", -0.12)),
        (("sin(x)", -0.88), ("v", -0.20)),
    ),
    "cubic_drag": (
        (("x", -1.16), ("v", -0.14), ("v^3", -0.024)),
        (("x", -1.39), ("v", -0.18), ("v^3", -0.019)),
        (("x", -0.99), ("v", -0.12), ("v^3", -0.031)),
    ),
    "cross_damping": (
        (("x", -1.18), ("v", -0.15), ("xv", -0.042)),
        (("x", -1.41), ("v", -0.18), ("xv", -0.035)),
        (("x", -0.93), ("v", -0.13), ("xv", -0.055)),
    ),
    "biased_oscillator": (
        (("1", 0.11), ("x", -1.14), ("v", -0.16)),
        (("1", -0.15), ("x", -1.39), ("v", -0.13)),
        (("1", 0.19), ("x", -0.94), ("v", -0.21)),
    ),
}

ARMS = (
    "random_restart",
    "boolean_gp",
    "genetic_algorithm",
    "mmlm_v1",
    "mmlm_v2",
    "mmlm_v3",
    "dqc_position_only",
    "dqc_physics_informed",
    "rff_position_only",
    "rff_physics_informed",
)
PRIMARY_COMPARISONS = {
    "dqc_physics_informed_vs_rff_physics_informed": (
        "dqc_physics_informed",
        "rff_physics_informed",
    ),
    "mmlm_v3_vs_mmlm_v2": ("mmlm_v3", "mmlm_v2"),
    "mmlm_v3_vs_genetic_algorithm": ("mmlm_v3", "genetic_algorithm"),
}
SECONDARY_COMPARISONS = {
    "dqc_physics_informed_vs_dqc_position_only": (
        "dqc_physics_informed",
        "dqc_position_only",
    ),
    "rff_physics_informed_vs_rff_position_only": (
        "rff_physics_informed",
        "rff_position_only",
    ),
    "dqc_physics_informed_vs_mmlm_v3": (
        "dqc_physics_informed",
        "mmlm_v3",
    ),
    "mmlm_v3_vs_boolean_gp": ("mmlm_v3", "boolean_gp"),
}
FROZEN_FILES = (
    "docs/PREREG-QED-004-UNIFIED-BLIND-COMPARISON.md",
    "apedp_dyn/qed/blind.py",
    "apedp_mmlm/classical_rff_qed.py",
    "apedp_mmlm/differentiable_qed.py",
    "apedp_mmlm/quantum_discovery.py",
    "apedp_dyn/qed/arms.py",
    "apedp_dyn/qed/library.py",
    "apedp_dyn/qed/objective.py",
    "apedp_dyn/qed/records.py",
    "apedp_dyn/qed/referee.py",
    "apedp_dyn/qed/tasks.py",
    "scripts/benchmark_qed_004_unified.py",
)


def _rhs(
    state: np.ndarray,
    library: Any,
    support: tuple[int, ...],
    coefficients: tuple[float, ...],
) -> np.ndarray:
    design = library.design_matrix(np.asarray(state, dtype=float).reshape(1, -1))[0]
    acceleration = float(design[list(support)] @ np.asarray(coefficients, dtype=float))
    return np.asarray([float(state[1]), acceleration], dtype=float)


def _integrate(
    initial: tuple[float, float],
    library: Any,
    support: tuple[int, ...],
    coefficients: tuple[float, ...],
) -> np.ndarray:
    states = np.empty((STEPS, 2), dtype=float)
    states[0] = np.asarray(initial, dtype=float)
    for index in range(STEPS - 1):
        current = states[index]
        k1 = _rhs(current, library, support, coefficients)
        k2 = _rhs(current + (DT / 2.0) * k1, library, support, coefficients)
        k3 = _rhs(current + (DT / 2.0) * k2, library, support, coefficients)
        k4 = _rhs(current + DT * k3, library, support, coefficients)
        following = current + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(following)) or float(np.max(np.abs(following))) > 1e4:
            raise ValueError(f"generated trajectory diverged at row {index + 1}")
        states[index + 1] = following
    return states


def _observe(
    clean: np.ndarray,
    scales: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    observed = clean + rng.normal(0.0, NOISE * scales, clean.shape)
    acceleration = savgol_filter(
        observed[:, 1],
        window_length=SAVGOL_WINDOW,
        polyorder=SAVGOL_POLYORDER,
        deriv=1,
        delta=DT,
        mode="interp",
    )
    return np.asarray(observed, dtype=float), np.asarray(acceleration, dtype=float)


def build_task(
    family: str,
    variant: int,
    *,
    data_seed: int | None = None,
    budget: int = OBJECTIVE_FIT_BUDGET,
) -> DiscoveryTask:
    if family not in FAMILIES:
        raise KeyError(f"unknown equation family {family!r}")
    if isinstance(variant, bool) or not isinstance(variant, int) or not 0 <= variant < 3:
        raise IndexError("variant must be 0, 1 or 2")
    family_index = tuple(FAMILIES).index(family)
    seed = (
        DATA_SEED_BASE + family_index * 100 + variant
        if data_seed is None
        else int(data_seed)
    )
    library = oscillator_library()
    named = FAMILIES[family][variant]
    by_name = {name: float(value) for name, value in named}
    support = tuple(sorted(library.index_of(name) for name, _ in named))
    coefficients = tuple(by_name[library.names[index]] for index in support)

    clean_development = [
        _integrate(initial, library, support, coefficients) for initial in DEV_IC
    ]
    clean_development_all = np.concatenate(clean_development, axis=0)
    scales = np.maximum(np.std(clean_development_all, axis=0), 0.15)
    noise_rng = np.random.default_rng(seed)
    dev_segments: list[np.ndarray] = []
    derivative_segments: list[np.ndarray] = []
    for clean in clean_development:
        observed, derivative = _observe(clean, scales, noise_rng)
        dev_segments.append(observed)
        derivative_segments.append(derivative)

    clean_holdout = _integrate(HOLD_IC[variant], library, support, coefficients)
    holdout_states, holdout_target = _observe(
        clean_holdout,
        scales,
        np.random.default_rng(seed + 65537),
    )
    dev_states = np.concatenate(dev_segments, axis=0)
    dev_target = np.concatenate(derivative_segments, axis=0)
    penalty = PENALTY_FRACTION * max(float(np.var(dev_target)), 1e-10)
    return DiscoveryTask(
        name=f"qed-004/{family}/case-{variant + 1}",
        library=library,
        dev_states=dev_states,
        dev_target=dev_target,
        holdout_states=holdout_states,
        holdout_target=holdout_target,
        dt=DT,
        discovered=1,
        kinematic_pairs=((0, 1),),
        truth_support=support,
        truth_coefficients=coefficients,
        penalty=float(penalty),
        budget=int(budget),
        noise_level=NOISE,
        seed=seed,
        derivation=f"QED-004 fresh synthetic ODE: {family}, coefficient setting {variant + 1}",
    )


def _run_arm(name: str, view: DevelopmentOnlyTask, seed: int):
    """Run a proposer with only the detached development view."""
    if name == "mmlm_v1":
        return MMLMQEDProposer().run_task(view, seed=seed)
    if name == "mmlm_v2":
        return MMLMQEDProposerV2().run_task(view, seed=seed)
    if name == "mmlm_v3":
        return MMLMQEDProposerV3().run_task(view, seed=seed)
    if name in {"dqc_position_only", "dqc_physics_informed"}:
        proposer = DifferentiableQuantumTrajectoryEquationProposer(
            trajectory_count=TRAJECTORY_COUNT,
            trajectory_length=STEPS,
            **DQC_CONFIG,
            physics_informed=(name == "dqc_physics_informed"),
        )
        return proposer.run_task(view, seed=seed, budget=view.budget)
    if name in {"rff_position_only", "rff_physics_informed"}:
        proposer = RandomFourierTrajectoryEquationProposer(
            trajectory_count=TRAJECTORY_COUNT,
            trajectory_length=STEPS,
            **RFF_CONFIG,
            physics_informed=(name == "rff_physics_informed"),
        )
        return proposer.run_task(view, seed=seed, budget=view.budget)
    if name in {"boolean_gp", "random_restart", "genetic_algorithm"}:
        return run_arm(name, view, seed=seed)
    raise KeyError(f"unknown QED-004 arm: {name}")


def _evaluate(
    name: str,
    task: DiscoveryTask,
    seed: int,
    *,
    problem_id: str,
) -> dict[str, Any]:
    # The only object that crosses the proposer boundary is the new DTO. It has
    # no reference back to task and no holdout/truth fields. The evaluator keeps
    # task private and invokes the referee only after the proposer has returned.
    view = DevelopmentOnlyTask.from_discovery_task(task, problem_id=problem_id)
    forbidden = (
        "holdout_states",
        "holdout_target",
        "truth_support",
        "truth_coefficients",
        "seed",
        "derivation",
        "original_task",
    )
    if any(hasattr(view, field) for field in forbidden):
        raise AssertionError("development-only task view exposes forbidden evaluator information")

    result = _run_arm(name, view, seed)
    if result.evaluations > view.budget:
        raise AssertionError(f"{name} exceeded the {view.budget}-fit objective budget")

    adjudication = adjudicate(
        task,
        result,
        seed=task.seed * 1_000_003 + seed,
        bootstrap_samples=BOOTSTRAP_SAMPLES,
        stability_replicates=STABILITY_REPLICATES,
    )
    as_dict = getattr(adjudication, "as_dict", None)
    decision = as_dict() if callable(as_dict) else dict(adjudication)
    checks = decision.get("checks", [])
    detail = dict(result.detail)
    formula = (
        task.render(result.best.support, result.best.coefficients)
        if result.best is not None
        else None
    )
    dqc_fit = detail.get("dqc_fit", {})
    rff_fit = detail.get("rff_fit", {})
    return {
        "arm": name,
        "problem_id": problem_id,
        "task_id": task.name,
        "family": task.name.split("/")[1],
        "data_seed": task.seed,
        "search_seed": int(seed),
        "status": decision["status"],
        "recovered": bool(decision["recovered"]),
        "primary_success": decision["status"] == VALID and bool(decision["recovered"]),
        "full_five_check_certificate": (
            len(checks) == 5 and all(bool(check.get("passed")) for check in checks)
        ),
        "support": list(decision["support"]),
        "formula": formula,
        "coefficients": list(decision["coefficients"]),
        "holdout_r2": decision["holdout_r2"],
        "checks": checks,
        "adjudication": decision,
        "search": result.as_dict(task.library),
        "objective_fits": int(result.evaluations),
        "objective_fit_budget": int(result.budget),
        "statevector_evaluations": dqc_fit.get("statevector_evaluations_total"),
        "rff_feature_rows_evaluated": rff_fit.get("feature_rows_evaluated_total"),
        "model_trainable_parameters": (
            DQC_TRAINABLE_PARAMETERS
            if name.startswith("dqc_")
            else RFF_TRAINABLE_PARAMETERS
            if name.startswith("rff_")
            else None
        ),
        "training_mode": detail.get("training_mode")
        or dqc_fit.get("training_mode")
        or rff_fit.get("training_mode"),
        "model_diagnostics": detail.get("trajectory_prediction_diagnostics")
        or detail.get("trajectory_diagnostics"),
        "wall_seconds": float(result.seconds),
        "conditional_residual_screen": detail.get("conditional_residual_screen"),
        "conditional_screen_candidates_scored": int(
            detail.get("conditional_screen_candidates_scored", 0)
        ),
        "proposer_reported_holdout_accessed": detail.get("holdout_accessed"),
        "proposer_input_fields": (
            "problem_id, library, dev_states, dev_target, dt, penalty, budget"
        ),
        "blind_boundary_passed": True,
    }


def _summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    selected = [row for row in rows if row["arm"] == arm]
    statuses: dict[str, int] = defaultdict(int)
    for row in selected:
        statuses[row["status"]] += 1
    sv = [row["statevector_evaluations"] for row in selected if row["statevector_evaluations"] is not None]
    rff_rows = [
        row["rff_feature_rows_evaluated"]
        for row in selected
        if row["rff_feature_rows_evaluated"] is not None
    ]
    return {
        "evaluated_blocks": len(selected),
        "primary_successes": sum(bool(row["primary_success"]) for row in selected),
        "exact_support_recoveries": sum(bool(row["recovered"]) for row in selected),
        "full_five_check_certificates": sum(
            bool(row["full_five_check_certificate"]) for row in selected
        ),
        "alternatives": statuses["ALTERNATIVE"],
        "invalid": statuses["INVALID"],
        "abstentions": statuses["ABSTAIN"],
        "mean_objective_fits": (
            float(np.mean([row["objective_fits"] for row in selected])) if selected else None
        ),
        "mean_statevector_evaluations": float(np.mean(sv)) if sv else None,
        "mean_rff_feature_rows_evaluated": float(np.mean(rff_rows)) if rff_rows else None,
        "mean_wall_seconds": (
            float(np.mean([row["wall_seconds"] for row in selected])) if selected else None
        ),
        "mean_conditional_candidates_scored": (
            float(np.mean([row["conditional_screen_candidates_scored"] for row in selected]))
            if selected else None
        ),
    }


def _paired_family_comparison(
    rows: list[dict[str, Any]],
    candidate: str,
    baseline: str,
) -> dict[str, Any]:
    """Pair methods by family, averaging seeds within systems and systems within family."""
    per_family: dict[str, dict[str, dict[str, list[bool]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in rows:
        per_family[row["family"]][row["task_id"]][row["arm"]].append(
            bool(row["primary_success"])
        )

    wins = losses = ties = 0
    family_differences: dict[str, float] = {}
    for family, systems in per_family.items():
        candidate_rates: list[float] = []
        baseline_rates: list[float] = []
        for methods in systems.values():
            candidate_runs = methods.get(candidate, [])
            baseline_runs = methods.get(baseline, [])
            if candidate_runs and baseline_runs:
                candidate_rates.append(float(np.mean(candidate_runs)))
                baseline_rates.append(float(np.mean(baseline_runs)))
        if not candidate_rates:
            continue
        difference = float(np.mean(candidate_rates) - np.mean(baseline_rates))
        family_differences[family] = difference
        if difference > 0.0:
            wins += 1
        elif difference < 0.0:
            losses += 1
        else:
            ties += 1

    discordant = wins + losses
    p_value = (
        float(binomtest(wins, discordant, 0.5, alternative="greater").pvalue)
        if discordant
        else 1.0
    )
    return {
        "candidate": candidate,
        "baseline": baseline,
        "independent_family_units": len(family_differences),
        "candidate_family_wins": wins,
        "candidate_family_losses": losses,
        "ties": ties,
        "family_mean_success_rate_differences": family_differences,
        "mean_family_success_rate_difference": (
            float(np.mean(list(family_differences.values()))) if family_differences else None
        ),
        "discordant_families": discordant,
        "one_sided_exact_sign_p": p_value,
        "statistical_unit": "equation family; coefficient settings averaged within family",
    }


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, name in enumerate(ordered):
        candidate = min(1.0, float(p_values[name]) * (len(ordered) - rank))
        running_max = max(running_max, candidate)
        adjusted[name] = running_max
    return adjusted


def _hash_files() -> dict[str, str]:
    return {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path in FROZEN_FILES
    }


def run_benchmark(
    *,
    systems_per_family: int = 3,
    search_seeds: tuple[int, ...] = SEARCH_SEEDS,
    budget: int = OBJECTIVE_FIT_BUDGET,
) -> dict[str, Any]:
    if not 1 <= systems_per_family <= 3:
        raise ValueError("systems_per_family must be between 1 and 3")
    if not search_seeds:
        raise ValueError("at least one search seed is required")
    if budget < 32:
        raise ValueError("objective-fit budget must be at least 32 for MMLM QED")
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    eligible_by_family: dict[str, int] = defaultdict(int)
    requested = systems_per_family * len(FAMILIES)
    for family_index, family in enumerate(FAMILIES):
        for variant in range(systems_per_family):
            data_seed = DATA_SEED_BASE + family_index * 100 + variant
            task = build_task(family, variant, data_seed=data_seed, budget=budget)
            oracle = oracle_sweep(task)
            eligible = (
                bool(oracle.get("agrees_with_truth"))
                and float(oracle.get("margin", 0.0)) > 0.0
            )
            case: dict[str, Any] = {
                "task_id": task.name,
                "family": family,
                "variant": variant,
                "data_seed": data_seed,
                "development_rows": int(task.dev_states.shape[0]),
                "holdout_rows": int(task.holdout_states.shape[0]),
                "planted_support": list(task.truth_names),
                "planted_coefficients": list(task.truth_coefficients),
                "penalty": float(task.penalty),
                "oracle_eligible": eligible,
                "oracle": oracle,
                "arm_rows": [],
            }
            if eligible:
                eligible_by_family[family] += 1
                # No family, variant, seed or run-order information is encoded
                # in the identifier given to the proposer.
                problem_id = "blind-problem"
                for seed in search_seeds:
                    for arm in ARMS:
                        row = _evaluate(arm, task, seed, problem_id=problem_id)
                        rows.append(row)
                        case["arm_rows"].append(row)
            else:
                case["ineligibility_reason"] = (
                    "development-only exhaustive support oracle did not uniquely select "
                    "the planted support with a positive runner-up margin"
                )
            cases.append(case)

    eligible_count = sum(bool(case["oracle_eligible"]) for case in cases)
    gate_passed = (
        eligible_count >= math.ceil(0.75 * requested)
        and all(eligible_by_family.get(family, 0) >= 2 for family in FAMILIES)
    )
    summaries = {arm: _summary(rows, arm) for arm in ARMS}

    primary = {
        label: _paired_family_comparison(rows, *methods)
        for label, methods in PRIMARY_COMPARISONS.items()
    }
    primary_adjusted = _holm_adjust(
        {label: item["one_sided_exact_sign_p"] for label, item in primary.items()}
    )
    for label, item in primary.items():
        item["holm_adjusted_p_across_primary_hypotheses"] = primary_adjusted[label]

    secondary = {
        label: _paired_family_comparison(rows, *methods)
        for label, methods in SECONDARY_COMPARISONS.items()
    }
    secondary_adjusted = _holm_adjust(
        {label: item["one_sided_exact_sign_p"] for label, item in secondary.items()}
    )
    for label, item in secondary.items():
        item["holm_adjusted_p_across_secondary_hypotheses"] = secondary_adjusted[label]

    dqc_summary = summaries["dqc_physics_informed"]
    rff_summary = summaries["rff_physics_informed"]
    dqc_bad_rate = (
        (dqc_summary["alternatives"] + dqc_summary["invalid"])
        / dqc_summary["evaluated_blocks"]
        if dqc_summary["evaluated_blocks"]
        else 1.0
    )
    rff_bad_rate = (
        (rff_summary["alternatives"] + rff_summary["invalid"])
        / rff_summary["evaluated_blocks"]
        if rff_summary["evaluated_blocks"]
        else 1.0
    )
    dqc_vs_rff = primary["dqc_physics_informed_vs_rff_physics_informed"]
    v3_vs_v2 = primary["mmlm_v3_vs_mmlm_v2"]
    v3_vs_ga = primary["mmlm_v3_vs_genetic_algorithm"]
    dqc_superiority = bool(
        dqc_vs_rff["candidate_family_wins"] > dqc_vs_rff["candidate_family_losses"]
        and dqc_vs_rff["holm_adjusted_p_across_primary_hypotheses"] < 0.05
        and dqc_bad_rate <= rff_bad_rate
    )
    v3_incremental_gain = bool(
        v3_vs_v2["candidate_family_wins"] > v3_vs_v2["candidate_family_losses"]
        and v3_vs_v2["holm_adjusted_p_across_primary_hypotheses"] < 0.05
    )
    v3_superiority = bool(
        v3_vs_ga["candidate_family_wins"] > v3_vs_ga["candidate_family_losses"]
        and v3_vs_ga["holm_adjusted_p_across_primary_hypotheses"] < 0.05
    )

    family_summaries: dict[str, dict[str, Any]] = {}
    for family in FAMILIES:
        family_rows = [row for row in rows if row["family"] == family]
        family_summaries[family] = {
            arm: _summary(family_rows, arm) for arm in ARMS
        }

    return {
        "record": RECORD,
        "schema": SCHEMA,
        "generated_on": date.today().isoformat(),
        "status": "MEASURED_RESULT" if gate_passed else "INSUFFICIENT_IDENTIFIABILITY",
        "scope": {
            "requested_systems": requested,
            "eligible_systems": eligible_count,
            "ineligible_systems": requested - eligible_count,
            "eligible_per_family": dict(eligible_by_family),
            "identifiability_gate_passed": bool(gate_passed),
            "minimum_eligible_fraction": 0.75,
            "minimum_eligible_systems_per_family": 2,
            "fixed_library_contains_all_planted_terms": True,
            "synthetic_only": True,
            "new_seed_family": True,
            "new_initial_conditions": True,
        },
        "primary_outcome": "APEDP referee status VALID and exact planted support recovered",
        "blind_boundary": {
            "proposer_input_type": "DevelopmentOnlyTask",
            "allowed_fields": [
                "problem_id",
                "library",
                "dev_states",
                "dev_target",
                "dt",
                "penalty",
                "budget",
            ],
            "withheld_fields": [
                "holdout_states",
                "holdout_target",
                "truth_support",
                "truth_coefficients",
                "seed",
                "derivation",
                "original DiscoveryTask reference",
            ],
            "development_arrays_are_copied_and_read_only": True,
            "adjudicator_receives_full_task_only_after_proposal": True,
            "security_limit": (
                "DTO/API boundary, not a sandbox for malicious same-process Python; "
                "untrusted executable proposers require process/container isolation"
            ),
        },
        "model_capacity": {
            "dqc_trainable_parameters": DQC_TRAINABLE_PARAMETERS,
            "rff_trainable_parameters": RFF_TRAINABLE_PARAMETERS,
            "dqc_rff_trainable_parameters_matched": (
                DQC_TRAINABLE_PARAMETERS == RFF_TRAINABLE_PARAMETERS
            ),
            "dqc": DQC_CONFIG,
            "rff": RFF_CONFIG,
            "compute_fairness": (
                "objective-fit budgets matched; statevector evaluations, feature rows, "
                "training time and total wall time separately reported; no equal-compute claim"
            ),
        },
        "protocol": {
            "path": "docs/PREREG-QED-004-UNIFIED-BLIND-COMPARISON.md",
            "data_seed_base": DATA_SEED_BASE,
            "search_seeds": list(search_seeds),
            "noise": NOISE,
            "dt": DT,
            "steps_per_trajectory": STEPS,
            "development_trajectories": TRAJECTORY_COUNT,
            "development_initial_conditions": [list(x) for x in DEV_IC],
            "holdout_initial_conditions": [list(x) for x in HOLD_IC],
            "objective_fit_budget": budget,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "stability_replicates": STABILITY_REPLICATES,
            "arms": list(ARMS),
            "primary_comparisons": {
                key: {"candidate": value[0], "baseline": value[1]}
                for key, value in PRIMARY_COMPARISONS.items()
            },
            "secondary_comparisons": {
                key: {"candidate": value[0], "baseline": value[1]}
                for key, value in SECONDARY_COMPARISONS.items()
            },
            "statistical_unit": (
                "six equation families; search seeds averaged within generated system, "
                "three coefficient settings averaged within family"
            ),
        },
        "arm_summary": summaries,
        "family_summary": family_summaries,
        "primary_comparisons": primary,
        "secondary_comparisons": secondary,
        "claims": {
            "dqc_physics_informed_superiority_over_rff_physics_informed": dqc_superiority,
            "mmlm_v3_superiority_over_genetic_algorithm": v3_superiority,
            "mmlm_v3_incremental_gain_over_v2": v3_incremental_gain,
            "quantum_advantage_claimed": False,
            "out_of_grammar_discovery_claimed": False,
        },
        "cases": cases,
        "evaluation_rows": rows,
        "runtime_seconds": float(time.perf_counter() - started),
        "reproducibility": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "source_sha256": _hash_files(),
        },
        "limitations": [
            "All tasks are synthetic dimensionless ODE systems.",
            "All planted terms are represented in the fixed ten-term grammar; this is not out-of-grammar discovery.",
            "DQC uses a classical statevector simulator and establishes no quantum hardware advantage.",
            "Equal objective-fit budgets do not equalise all computation; costs are reported separately.",
            "Six equation families are the inferential units; coefficient settings are not treated as independent mechanisms.",
            "The development-only DTO is an API boundary, not an operating-system sandbox for malicious same-process code.",
            "A positive result does not establish broad STEM/finance discovery or frontier-model superiority.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/qed_004_unified_blind.json")
    parser.add_argument("--systems-per-family", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEARCH_SEEDS))
    parser.add_argument("--budget", type=int, default=OBJECTIVE_FIT_BUDGET)
    args = parser.parse_args(argv)
    record = run_benchmark(
        systems_per_family=args.systems_per_family,
        search_seeds=tuple(args.seeds),
        budget=args.budget,
    )
    record["reproducibility"]["command"] = (
        "python scripts/benchmark_qed_004_unified.py "
        f"--systems-per-family {args.systems_per_family} "
        f"--seeds {' '.join(map(str, args.seeds))} --budget {args.budget}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Identifiability: {record['scope']['eligible_systems']}/"
        f"{record['scope']['requested_systems']} "
        + ("PASS" if record["scope"]["identifiability_gate_passed"] else "FAIL")
    )
    for arm, summary in record["arm_summary"].items():
        print(
            f"{arm:24s} success={summary['primary_successes']}/"
            f"{summary['evaluated_blocks']} certificates={summary['full_five_check_certificates']} "
            f"fits={summary['mean_objective_fits']} wall_s={summary['mean_wall_seconds']}"
        )
    for label, comparison in record["primary_comparisons"].items():
        print(
            f"{label:58s} wins={comparison['candidate_family_wins']} "
            f"losses={comparison['candidate_family_losses']} ties={comparison['ties']} "
            f"p={comparison['one_sided_exact_sign_p']:.6g} "
            f"Holm={comparison['holm_adjusted_p_across_primary_hypotheses']:.6g}"
        )
    print(
        "Claims: "
        + json.dumps(record["claims"], sort_keys=True)
    )
    print(f"Raw record: {args.output}")
    return 0 if record["scope"]["identifiability_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
