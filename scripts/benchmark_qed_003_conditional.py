#!/usr/bin/env python3
"""Fresh-system comparison of conditional-residual MMLM QED V3 against controls."""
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
from apedp_dyn.qed.library import oscillator_library  # noqa: E402
from apedp_dyn.qed.records import oracle_sweep  # noqa: E402
from apedp_dyn.qed.referee import VALID, adjudicate  # noqa: E402
from apedp_dyn.qed.tasks import DiscoveryTask  # noqa: E402
from apedp_mmlm.quantum_discovery import (  # noqa: E402
    MMLMQEDProposer,
    MMLMQEDProposerV2,
    MMLMQEDProposerV3,
)

RECORD = "qed_003_conditional_residual_mmlm"
SCHEMA = "apedp.qed.conditional/1"
DATA_SEED_BASE = 20331205
SEARCH_SEEDS = (313, 919)
NOISE_LEVEL = 0.0015
DT = 0.015
STEPS = 240
SAVGOL_WINDOW = 21
SAVGOL_ORDER = 3
PENALTY_FRACTION = 0.00015
OBJECTIVE_BUDGET = 64
BOOTSTRAP_SAMPLES = 200
STABILITY_REPLICATES = 16
DEVELOPMENT_INITIALS = (
    (2.15, -0.62),
    (-1.85, 1.18),
    (0.72, 2.05),
    (-1.12, -1.82),
)
HOLDOUT_INITIALS = (
    (1.92, 0.86),
    (-2.15, -0.92),
    (1.28, -1.66),
)
FAMILIES: dict[str, tuple[tuple[tuple[str, float], ...], ...]] = {
    "harmonic": (
        (("x", -1.31), ("v", -0.23)),
        (("x", -0.78), ("v", -0.31)),
        (("x", -1.72), ("v", -0.16)),
    ),
    "duffing": (
        (("x", -1.12), ("v", -0.20), ("x^3", -0.12)),
        (("x", -0.95), ("v", -0.14), ("x^3", -0.07)),
        (("x", -1.48), ("v", -0.25), ("x^3", -0.09)),
    ),
    "pendulum": (
        (("sin(x)", -1.25), ("v", -0.18)),
        (("sin(x)", -1.60), ("v", -0.13)),
        (("sin(x)", -0.95), ("v", -0.24)),
    ),
    "cubic_drag": (
        (("x", -1.15), ("v", -0.18), ("v^3", -0.035)),
        (("x", -1.50), ("v", -0.20), ("v^3", -0.022)),
        (("x", -0.86), ("v", -0.22), ("v^3", -0.044)),
    ),
    "cross_damping": (
        (("x", -1.20), ("v", -0.16), ("xv", -0.045)),
        (("x", -1.55), ("v", -0.20), ("xv", -0.062)),
        (("x", -0.92), ("v", -0.15), ("xv", -0.078)),
    ),
    "biased_oscillator": (
        (("1", 0.13), ("x", -1.22), ("v", -0.19)),
        (("1", -0.16), ("x", -1.50), ("v", -0.16)),
        (("1", 0.21), ("x", -0.98), ("v", -0.23)),
    ),
}
ARMS = (
    "random_restart",
    "boolean_gp",
    "genetic_algorithm",
    "mmlm_hubo_qaoa_v1",
    "mmlm_hubo_qaoa_v2",
    "mmlm_hubo_qaoa_v3",
)
BASELINES = tuple(arm for arm in ARMS if arm != "mmlm_hubo_qaoa_v3")
FROZEN_FILES = (
    "docs/PREREG-QED-003-CONDITIONAL-RESIDUAL.md",
    "scripts/benchmark_qed_003_conditional.py",
    "apedp_mmlm/quantum_discovery.py",
    "apedp_dyn/qed/arms.py",
    "apedp_dyn/qed/library.py",
    "apedp_dyn/qed/objective.py",
    "apedp_dyn/qed/records.py",
    "apedp_dyn/qed/referee.py",
    "apedp_dyn/qed/tasks.py",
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
    observed = clean + rng.normal(0.0, NOISE_LEVEL * scales, clean.shape)
    derivative = savgol_filter(
        observed[:, 1],
        window_length=SAVGOL_WINDOW,
        polyorder=SAVGOL_ORDER,
        deriv=1,
        delta=DT,
        mode="interp",
    )
    return np.asarray(observed, dtype=float), np.asarray(derivative, dtype=float)


def build_task(
    family: str,
    variant: int,
    *,
    data_seed: int | None = None,
    budget: int = OBJECTIVE_BUDGET,
) -> DiscoveryTask:
    if family not in FAMILIES:
        raise KeyError(f"unknown equation family {family!r}")
    if not 0 <= variant < 3:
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
        _integrate(initial, library, support, coefficients)
        for initial in DEVELOPMENT_INITIALS
    ]
    clean_development_all = np.concatenate(clean_development, axis=0)
    scales = np.maximum(np.std(clean_development_all, axis=0), 0.15)
    noise_rng = np.random.default_rng(seed)
    observed_segments: list[np.ndarray] = []
    derivative_segments: list[np.ndarray] = []
    for clean in clean_development:
        observed, derivative = _observe(clean, scales, noise_rng)
        observed_segments.append(observed)
        derivative_segments.append(derivative)

    clean_holdout = _integrate(HOLDOUT_INITIALS[variant], library, support, coefficients)
    observed_holdout, holdout_derivative = _observe(
        clean_holdout,
        scales,
        np.random.default_rng(seed + 65537),
    )
    dev_states = np.concatenate(observed_segments, axis=0)
    dev_target = np.concatenate(derivative_segments, axis=0)
    penalty = PENALTY_FRACTION * max(float(np.var(dev_target)), 1e-10)

    return DiscoveryTask(
        name=f"qed-003/{family}/case-{variant + 1}",
        library=library,
        dev_states=dev_states,
        dev_target=dev_target,
        holdout_states=observed_holdout,
        holdout_target=holdout_derivative,
        dt=DT,
        discovered=1,
        kinematic_pairs=((0, 1),),
        truth_support=support,
        truth_coefficients=coefficients,
        penalty=float(penalty),
        budget=int(budget),
        noise_level=NOISE_LEVEL,
        seed=seed,
        derivation=f"fresh synthetic ODE family: {family}, coefficient setting {variant + 1}",
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _run_arm(name: str, task: DiscoveryTask, seed: int):
    if name == "mmlm_hubo_qaoa_v1":
        return MMLMQEDProposer(pair_exchange=False).run_task(task, seed=seed)
    if name == "mmlm_hubo_qaoa_v2":
        return MMLMQEDProposerV2().run_task(task, seed=seed)
    if name == "mmlm_hubo_qaoa_v3":
        return MMLMQEDProposerV3().run_task(task, seed=seed)
    return run_arm(name, task, seed=seed)


def _strict_success(decision: dict[str, Any]) -> bool:
    checks = decision.get("checks", [])
    return (
        decision.get("status") == VALID
        and bool(decision.get("recovered"))
        and len(checks) == 5
        and all(bool(check.get("passed")) for check in checks)
    )


def _evaluate(name: str, task: DiscoveryTask, seed: int) -> dict[str, Any]:
    result = _run_arm(name, task, seed)
    if result.evaluations > task.budget:
        raise AssertionError(f"{name} exceeded {task.budget} objective-fit budget")
    decision = adjudicate(
        task,
        result,
        seed=task.seed * 1_000_003 + seed,
        bootstrap_samples=BOOTSTRAP_SAMPLES,
        stability_replicates=STABILITY_REPLICATES,
    ).as_dict()
    checks = decision.get("checks", [])
    detail = dict(result.detail)
    return _json_safe({
        "arm": name,
        "task_id": task.name,
        "family": task.name.split("/")[1],
        "data_seed": task.seed,
        "search_seed": int(seed),
        "status": decision["status"],
        "recovered": bool(decision["recovered"]),
        "strict_success": _strict_success(decision),
        "valid_and_recovered": decision["status"] == VALID and bool(decision["recovered"]),
        "full_five_check_certificate": len(checks) == 5 and all(bool(c["passed"]) for c in checks),
        "support": list(decision["support"]),
        "coefficients": list(decision["coefficients"]),
        "holdout_r2": decision["holdout_r2"],
        "checks": checks,
        "adjudication": decision,
        "search": result.as_dict(task.library),
        "objective_fits": int(result.evaluations),
        "objective_fit_budget": int(result.budget),
        "wall_seconds": float(result.seconds),
        "conditional_residual_screen": detail.get("conditional_residual_screen"),
        "conditional_screen_candidates_scored": detail.get("conditional_screen_candidates_scored", 0),
        "selected_candidate_sources": detail.get("selected_candidate_sources"),
    })


def _summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    selected = [row for row in rows if row["arm"] == arm]
    statuses: dict[str, int] = defaultdict(int)
    for row in selected:
        statuses[row["status"]] += 1
    count = len(selected)
    return {
        "arm": arm,
        "blocks": count,
        "strict_successes": sum(bool(row["strict_success"]) for row in selected),
        "valid_and_recovered": sum(bool(row["valid_and_recovered"]) for row in selected),
        "full_five_check_certificates": sum(bool(row["full_five_check_certificate"]) for row in selected),
        "abstentions": statuses.get("ABSTAIN", 0),
        "alternatives": statuses.get("ALTERNATIVE", 0),
        "invalid": statuses.get("INVALID", 0),
        "mean_objective_fits": (
            float(np.mean([row["objective_fits"] for row in selected])) if count else None
        ),
        "mean_wall_seconds": (
            float(np.mean([row["wall_seconds"] for row in selected])) if count else None
        ),
        "mean_conditional_candidates_scored": (
            float(np.mean([row["conditional_screen_candidates_scored"] for row in selected]))
            if count else None
        ),
    }


def _paired_system_comparison(rows: list[dict[str, Any]], baseline: str) -> dict[str, Any]:
    by_system: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_system[row["task_id"]][row["arm"]].append(bool(row["strict_success"]))
    wins = losses = ties = 0
    deltas: list[float] = []
    for outcomes in by_system.values():
        v3 = outcomes.get("mmlm_hubo_qaoa_v3", [])
        other = outcomes.get(baseline, [])
        if not v3 or not other:
            continue
        delta = float(np.mean(v3) - np.mean(other))
        deltas.append(delta)
        if delta > 0.0:
            wins += 1
        elif delta < 0.0:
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
        "baseline": baseline,
        "paired_systems": wins + losses + ties,
        "v3_system_wins": wins,
        "v3_system_losses": losses,
        "ties": ties,
        "mean_per_system_strict_success_rate_difference": float(np.mean(deltas)) if deltas else None,
        "discordant_systems": discordant,
        "one_sided_exact_p": p_value,
        "statistical_unit": "generated system, search seeds averaged within system",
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
    budget: int = OBJECTIVE_BUDGET,
) -> dict[str, Any]:
    if not 1 <= systems_per_family <= 3:
        raise ValueError("systems_per_family must be between 1 and 3")
    if not search_seeds:
        raise ValueError("at least one search seed is required")
    if budget < 32:
        raise ValueError("objective budget must be at least 32")

    started = time.perf_counter()
    cases: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    eligible_by_family: dict[str, int] = defaultdict(int)
    for family in FAMILIES:
        for variant in range(systems_per_family):
            data_seed = DATA_SEED_BASE + tuple(FAMILIES).index(family) * 100 + variant
            task = build_task(family, variant, data_seed=data_seed, budget=budget)
            oracle = oracle_sweep(task)
            eligible = bool(oracle.get("agrees_with_truth")) and float(oracle.get("margin", 0.0)) > 0.0
            case: dict[str, Any] = {
                "task_id": task.name,
                "family": family,
                "variant": variant,
                "data_seed": data_seed,
                "development_rows": int(len(task.dev_states)),
                "holdout_rows": int(len(task.holdout_states)),
                "planted_support": list(task.truth_names),
                "planted_coefficients": list(task.truth_coefficients),
                "penalty": float(task.penalty),
                "budget_per_arm": budget,
                "oracle_eligible": eligible,
                "oracle": oracle,
                "runs": [],
            }
            if eligible:
                eligible_by_family[family] += 1
                for seed in search_seeds:
                    for arm in ARMS:
                        row = _evaluate(arm, task, seed)
                        rows.append(row)
                        case["runs"].append(row)
            else:
                case["ineligibility_reason"] = (
                    "development-only exhaustive oracle did not uniquely select the planted support"
                )
            cases.append(case)

    eligible_count = sum(bool(case["oracle_eligible"]) for case in cases)
    requested_count = systems_per_family * len(FAMILIES)
    gate_passed = (
        eligible_count >= math.ceil(0.75 * requested_count)
        and all(eligible_by_family.get(family, 0) >= 2 for family in FAMILIES)
    )
    summaries = {arm: _summary(rows, arm) for arm in ARMS}
    comparisons = {arm: _paired_system_comparison(rows, arm) for arm in BASELINES}
    adjusted = _holm_adjust(
        {arm: result["one_sided_exact_p"] for arm, result in comparisons.items()}
    )
    for arm, result in comparisons.items():
        result["holm_adjusted_p"] = adjusted[arm]

    by_system: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_system[row["task_id"]][row["arm"]].append(bool(row["strict_success"]))
    v3_only_systems = sum(
        1
        for outcome in by_system.values()
        if np.mean(outcome.get("mmlm_hubo_qaoa_v3", [0.0])) > 0.0
        and not any(np.mean(outcome.get(arm, [0.0])) > 0.0 for arm in BASELINES)
    )

    family_summary = {}
    for family in FAMILIES:
        family_rows = [row for row in rows if row["family"] == family]
        family_summary[family] = {arm: _summary(family_rows, arm) for arm in ARMS}

    return _json_safe({
        "record": RECORD,
        "schema": SCHEMA,
        "generated_on": date.today().isoformat(),
        "scope": {
            "requested_systems": requested_count,
            "eligible_systems": eligible_count,
            "ineligible_systems": requested_count - eligible_count,
            "eligible_per_family": dict(eligible_by_family),
            "identifiability_gate": {
                "passed": gate_passed,
                "minimum_overall_fraction": 0.75,
                "minimum_per_family": 2,
            },
            "fixed_library": list(oscillator_library().names),
            "synthetic_only": True,
            "fresh_seed_and_initial_condition_family": True,
        },
        "protocol": {
            "path": "docs/PREREG-QED-003-CONDITIONAL-RESIDUAL.md",
            "data_seed_base": DATA_SEED_BASE,
            "search_seeds": list(search_seeds),
            "noise_level": NOISE_LEVEL,
            "dt": DT,
            "steps_per_trajectory": STEPS,
            "development_initial_conditions": [list(x) for x in DEVELOPMENT_INITIALS],
            "holdout_initial_conditions": [list(x) for x in HOLDOUT_INITIALS],
            "objective_fit_budget": budget,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "stability_replicates": STABILITY_REPLICATES,
            "arms": list(ARMS),
            "v3": {
                "screened_top_k": 5,
                "qaoa_depth": 2,
                "qaoa_shots": 512,
                "conditional_candidate_limit": 12,
                "screen_method": "Frisch-Waugh-Lovell conditional partial residual screening",
                "screen_objective_fit_calls": 0,
                "screened_candidates_are_refit_with_real_objective": True,
            },
            "resource_fairness": (
                "equal distinct objective fits only; V3 matrix probes and residualisation solves "
                "are recorded separately; wall time is measured; QAOA is simulated classically"
            ),
        },
        "primary_outcome": "VALID + exact support + all five APEDP referee checks passed",
        "secondary_outcome": "VALID + exact support",
        "arm_summary": summaries,
        "family_summary": family_summary,
        "paired_v3_comparisons": comparisons,
        "v3_only_successful_systems": int(v3_only_systems),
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
            "The term grammar contains all planted terms; no out-of-grammar mechanism discovery is tested.",
            "All systems are synthetic dimensionless ODEs; no experimental physics data is used.",
            "The screen's matrix work is not charged as objective fits; it is separately measured and wall time is included.",
            "Equal objective-fit budgets do not equalise all computation.",
            "QAOA is classically statevector-simulated; no quantum hardware or quantum speedup is measured.",
            "A positive result is specific to these six known equation families and does not establish broad STEM discovery or frontier-model superiority.",
            "QED-001 and QED-002 remain unchanged historical results; the post-hoc V2 diagnostic is not confirmatory.",
        ],
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "qed_003_conditional_residual.json")
    parser.add_argument("--systems-per-family", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEARCH_SEEDS))
    parser.add_argument("--budget", type=int, default=OBJECTIVE_BUDGET)
    args = parser.parse_args(argv)
    record = run_benchmark(
        systems_per_family=args.systems_per_family,
        search_seeds=tuple(args.seeds),
        budget=args.budget,
    )
    record["reproducibility"]["command"] = (
        "python scripts/benchmark_qed_003_conditional.py "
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
        + ("PASS" if record["scope"]["identifiability_gate"]["passed"] else "FAIL")
    )
    for arm, summary in record["arm_summary"].items():
        print(
            f"{arm:20s} strict={summary['strict_successes']}/{summary['blocks']} "
            f"secondary={summary['valid_and_recovered']} "
            f"certificates={summary['full_five_check_certificates']} "
            f"fits={summary['mean_objective_fits']} "
            f"wall_s={summary['mean_wall_seconds']}"
        )
    for baseline, comparison in record["paired_v3_comparisons"].items():
        print(
            f"V3 vs {baseline:20s} wins={comparison['v3_system_wins']} "
            f"losses={comparison['v3_system_losses']} ties={comparison['ties']} "
            f"p={comparison['one_sided_exact_p']:.6g} "
            f"Holm={comparison['holm_adjusted_p']:.6g}"
        )
    print(f"V3-only successful systems: {record['v3_only_successful_systems']}")
    print(f"Raw record: {args.output}")
    return 0 if record["scope"]["identifiability_gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
