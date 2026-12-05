#!/usr/bin/env python3
"""Frozen multi-system evaluation of MMLM-assisted quantum equation discovery."""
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

from apedp_dyn.qed.arms import ARMS, ArmResult, run_arm  # noqa: E402
from apedp_dyn.qed.library import oscillator_library  # noqa: E402
from apedp_dyn.qed.records import oracle_sweep  # noqa: E402
from apedp_dyn.qed.referee import VALID, adjudicate  # noqa: E402
from apedp_dyn.qed.tasks import DiscoveryTask  # noqa: E402
from apedp_mmlm.quantum_discovery import MMLMQEDProposer  # noqa: E402

RECORD_NAME = "qed_002_mmlm_multisystem"
SCHEMA = "qed.mmlm.multisystem/1"
DATA_SEED_BASE = 20261205
SEARCH_SEEDS = (101, 202)
NOISE_LEVEL = 0.0015
DT = 0.015
STEPS = 240
SAVGOL_WINDOW = 21
SAVGOL_POLYORDER = 3
PENALTY_FRACTION = 0.00015
OBJECTIVE_BUDGET = 64
BOOTSTRAP_SAMPLES = 200
STABILITY_REPLICATES = 16
MMLM_SCREENED_TOP_K = 5
MMLM_QAOA_DEPTH = 2
MMLM_SHOTS = 512
DEVELOPMENT_INITIALS = ((2.0, 0.0), (-2.0, 0.7), (0.6, 1.8), (-1.0, -1.6))
HOLDOUT_INITIALS = ((2.25, -0.8), (-2.2, 0.7), (1.6, 1.4))
FAMILIES: dict[str, tuple[tuple[tuple[str, float], ...], ...]] = {
    "harmonic": (
        (("x", -1.20), ("v", -0.16)),
        (("x", -1.55), ("v", -0.13)),
        (("x", -0.95), ("v", -0.20)),
    ),
    "duffing": (
        (("x", -1.10), ("v", -0.14), ("x^3", -0.09)),
        (("x", -1.35), ("v", -0.18), ("x^3", -0.07)),
        (("x", -0.90), ("v", -0.12), ("x^3", -0.13)),
    ),
    "pendulum": (
        (("sin(x)", -1.25), ("v", -0.15)),
        (("sin(x)", -1.55), ("v", -0.11)),
        (("sin(x)", -0.95), ("v", -0.20)),
    ),
    "cubic_drag": (
        (("x", -1.20), ("v", -0.12), ("v^3", -0.025)),
        (("x", -1.45), ("v", -0.17), ("v^3", -0.020)),
        (("x", -0.95), ("v", -0.15), ("v^3", -0.040)),
    ),
    "cross_damping": (
        (("x", -1.15), ("v", -0.16), ("xv", -0.055)),
        (("x", -1.40), ("v", -0.13), ("xv", -0.040)),
        (("x", -0.95), ("v", -0.20), ("xv", -0.075)),
    ),
    "biased_oscillator": (
        (("1", 0.14), ("x", -1.15), ("v", -0.13)),
        (("1", -0.18), ("x", -1.40), ("v", -0.16)),
        (("1", 0.22), ("x", -0.95), ("v", -0.19)),
    ),
}
CLASSICAL_ARMS = tuple(ARMS)
ALL_ARMS = (*CLASSICAL_ARMS, "mmlm_hubo_qaoa")
FROZEN_FILES = (
    "docs/PREREG-QED-002-MMLM-MULTISYSTEM.md",
    "scripts/benchmark_qed_002_mmlm.py",
    "apedp_dyn/qed/arms.py",
    "apedp_dyn/qed/library.py",
    "apedp_dyn/qed/objective.py",
    "apedp_dyn/qed/records.py",
    "apedp_dyn/qed/referee.py",
    "apedp_dyn/qed/tasks.py",
    "apedp_mmlm/quantum_discovery.py",
    "apedp_mmlm/engines.py",
    "tests/test_qed_002_mmlm.py",
    ".github/workflows/qed-002-mmlm.yml",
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


def _observe_and_differentiate(
    clean: np.ndarray,
    scales: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    observed = clean + rng.normal(
        loc=0.0,
        scale=NOISE_LEVEL * scales,
        size=clean.shape,
    )
    derivative = savgol_filter(
        observed[:, 1],
        window_length=SAVGOL_WINDOW,
        polyorder=SAVGOL_POLYORDER,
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
    """Create one deterministic task; proposers receive only task.objective()."""
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family!r}; expected one of {tuple(FAMILIES)}")
    if not 0 <= variant < len(FAMILIES[family]):
        raise IndexError(f"variant {variant} is out of range for {family}")
    family_index = tuple(FAMILIES).index(family)
    seed = DATA_SEED_BASE + family_index * 100 + variant if data_seed is None else int(data_seed)
    library = oscillator_library()
    named_coefficients = FAMILIES[family][variant]
    coefficient_by_name = {name: float(value) for name, value in named_coefficients}
    support = tuple(sorted(library.index_of(name) for name, _ in named_coefficients))
    coefficients = tuple(coefficient_by_name[library.names[index]] for index in support)

    clean_development = [
        _integrate(initial, library, support, coefficients)
        for initial in DEVELOPMENT_INITIALS
    ]
    clean_development_array = np.concatenate(clean_development, axis=0)
    scales = np.maximum(np.std(clean_development_array, axis=0), 0.15)

    development_rng = np.random.default_rng(seed)
    observed_development: list[np.ndarray] = []
    development_derivatives: list[np.ndarray] = []
    for clean in clean_development:
        observed, derivative = _observe_and_differentiate(clean, scales, development_rng)
        observed_development.append(observed)
        development_derivatives.append(derivative)

    holdout_initial = HOLDOUT_INITIALS[variant]
    clean_holdout = _integrate(holdout_initial, library, support, coefficients)
    holdout_rng = np.random.default_rng(seed + 7919)
    observed_holdout, holdout_derivative = _observe_and_differentiate(
        clean_holdout, scales, holdout_rng
    )

    dev_states = np.concatenate(observed_development, axis=0)
    dev_target = np.concatenate(development_derivatives, axis=0)
    penalty = PENALTY_FRACTION * max(float(np.var(dev_target)), 1e-10)

    return DiscoveryTask(
        name=f"qed-002/{family}/case-{variant + 1}",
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
        derivation=f"synthetic dimensionless ODE family: {family}, coefficient setting {variant + 1}",
    )


def _hash_files() -> dict[str, str]:
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in FROZEN_FILES
    }


def _run_arm(name: str, task: DiscoveryTask, search_seed: int) -> ArmResult:
    if name == "mmlm_hubo_qaoa":
        proposer = MMLMQEDProposer(
            screened_top_k=MMLM_SCREENED_TOP_K,
            depth=MMLM_QAOA_DEPTH,
            shots=MMLM_SHOTS,
        )
        return proposer.run_task(task, seed=search_seed)
    return run_arm(name, task, seed=search_seed)


def _evaluate_arm(
    name: str,
    task: DiscoveryTask,
    search_seed: int,
    *,
    bootstrap_samples: int,
) -> dict[str, Any]:
    result = _run_arm(name, task, search_seed)
    if result.evaluations > task.budget:
        raise AssertionError(
            f"{name} spent {result.evaluations} fits over the {task.budget}-fit cap"
        )
    adjudication = adjudicate(
        task,
        result,
        seed=task.seed * 1_000_003 + search_seed,
        bootstrap_samples=bootstrap_samples,
        stability_replicates=STABILITY_REPLICATES,
    ).as_dict()
    candidate_formula = None
    if result.best is not None:
        candidate_formula = task.render(result.best.support, result.best.coefficients)
    checks = adjudication["checks"]
    return {
        "arm": name,
        "task_id": task.name,
        "family": task.name.split("/")[1],
        "data_seed": task.seed,
        "search_seed": int(search_seed),
        "status": adjudication["status"],
        "recovered": bool(adjudication["recovered"]),
        "primary_success": adjudication["status"] == VALID and bool(adjudication["recovered"]),
        "full_five_check_certificate": bool(checks) and all(bool(row["passed"]) for row in checks),
        "candidate_formula": candidate_formula,
        "candidate_support": list(adjudication["support"]),
        "candidate_coefficients": list(adjudication["coefficients"]),
        "holdout_r2": adjudication["holdout_r2"],
        "checks": checks,
        "adjudication": adjudication,
        "search": result.as_dict(task.library),
        "objective_fits": int(result.evaluations),
        "objective_fit_budget": int(result.budget),
        "wall_seconds": float(result.seconds),
    }


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    count = len(ordered)
    for rank, name in enumerate(ordered):
        candidate = min(1.0, float(p_values[name]) * (count - rank))
        running_max = max(running_max, candidate)
        adjusted[name] = running_max
    return adjusted


def _paired_comparison(rows: list[dict[str, Any]], baseline: str) -> dict[str, Any]:
    """Compare per-system rates; search seeds are repeated measures, not systems."""
    by_task: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_task[row["task_id"]][row["arm"]].append(bool(row["primary_success"]))

    wins = losses = ties = 0
    deltas: list[float] = []
    for outcomes in by_task.values():
        ours = outcomes.get("mmlm_hubo_qaoa", [])
        theirs = outcomes.get(baseline, [])
        if not ours or not theirs:
            continue
        delta = float(np.mean(ours) - np.mean(theirs))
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
        "mmlm_system_wins": wins,
        "mmlm_system_losses": losses,
        "ties": ties,
        "mean_per_system_success_rate_difference": float(np.mean(deltas)) if deltas else None,
        "discordant_systems": discordant,
        "one_sided_exact_p": p_value,
        "statistical_unit": "generated system; search seeds averaged within system",
    }


def _arm_summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    selected = [row for row in rows if row["arm"] == arm]
    statuses: dict[str, int] = defaultdict(int)
    for row in selected:
        statuses[row["status"]] += 1
    count = len(selected)
    return {
        "arm": arm,
        "evaluated_blocks": count,
        "primary_successes": sum(bool(row["primary_success"]) for row in selected),
        "exact_support_recoveries": sum(bool(row["recovered"]) for row in selected),
        "full_five_check_certificates": sum(
            bool(row["full_five_check_certificate"]) for row in selected
        ),
        "abstentions": statuses.get("ABSTAIN", 0),
        "alternatives": statuses.get("ALTERNATIVE", 0),
        "invalid": statuses.get("INVALID", 0),
        "mean_objective_fits": (
            float(np.mean([row["objective_fits"] for row in selected])) if count else None
        ),
        "mean_wall_seconds": (
            float(np.mean([row["wall_seconds"] for row in selected])) if count else None
        ),
    }


def run_benchmark(
    *,
    systems_per_family: int = 3,
    search_seeds: tuple[int, ...] = SEARCH_SEEDS,
    budget: int = OBJECTIVE_BUDGET,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    if not 1 <= systems_per_family <= 3:
        raise ValueError("systems_per_family must be between 1 and 3")
    if not search_seeds:
        raise ValueError("at least one search seed is required")
    if budget < 32:
        raise ValueError("budget must be at least 32 for the sparse cubic surrogate")

    cases: list[dict[str, Any]] = []
    evaluation_rows: list[dict[str, Any]] = []
    family_eligible: dict[str, int] = defaultdict(int)
    started = time.perf_counter()

    for family_index, family in enumerate(FAMILIES):
        for variant in range(systems_per_family):
            data_seed = DATA_SEED_BASE + family_index * 100 + variant
            task = build_task(family, variant, data_seed=data_seed, budget=budget)
            oracle = oracle_sweep(task)
            eligible = bool(oracle.get("agrees_with_truth")) and float(
                oracle.get("margin", 0.0)
            ) > 0.0
            case_record: dict[str, Any] = {
                "task_id": task.name,
                "family": family,
                "variant": variant,
                "data_seed": data_seed,
                "development_rows": int(task.dev_states.shape[0]),
                "holdout_rows": int(task.holdout_states.shape[0]),
                "library": list(task.library.names),
                "planted_support": list(task.truth_names),
                "planted_coefficients": list(task.truth_coefficients),
                "penalty": float(task.penalty),
                "budget_per_arm": int(budget),
                "oracle_eligible": eligible,
                "oracle": oracle,
                "arm_rows": [],
            }
            if eligible:
                family_eligible[family] += 1
                for search_seed in search_seeds:
                    for arm in ALL_ARMS:
                        row = _evaluate_arm(
                            arm,
                            task,
                            search_seed,
                            bootstrap_samples=bootstrap_samples,
                        )
                        evaluation_rows.append(row)
                        case_record["arm_rows"].append(row)
            else:
                case_record["ineligibility_reason"] = (
                    "the exhaustive development-only oracle did not uniquely select "
                    "the planted support with a positive runner-up margin"
                )
            cases.append(case_record)

    requested = systems_per_family * len(FAMILIES)
    eligible_count = sum(bool(case["oracle_eligible"]) for case in cases)
    gate_passed = (
        eligible_count >= math.ceil(0.75 * requested)
        and all(family_eligible.get(family, 0) >= 2 for family in FAMILIES)
    )

    summaries = {arm: _arm_summary(evaluation_rows, arm) for arm in ALL_ARMS}
    comparisons = {
        arm: _paired_comparison(evaluation_rows, arm)
        for arm in CLASSICAL_ARMS
    }
    raw_p = {arm: row["one_sided_exact_p"] for arm, row in comparisons.items()}
    adjusted = _holm_adjust(raw_p)
    for arm, row in comparisons.items():
        row["holm_adjusted_p"] = adjusted[arm]

    block_outcomes: dict[tuple[str, int], dict[str, bool]] = defaultdict(dict)
    for row in evaluation_rows:
        block_outcomes[(row["task_id"], row["search_seed"])][row["arm"]] = bool(
            row["primary_success"]
        )
    mmlm_only_blocks = sum(
        1
        for outcomes in block_outcomes.values()
        if outcomes.get("mmlm_hubo_qaoa", False)
        and not any(outcomes.get(arm, False) for arm in CLASSICAL_ARMS)
    )
    system_outcomes: dict[str, dict[str, list[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in evaluation_rows:
        system_outcomes[row["task_id"]][row["arm"]].append(bool(row["primary_success"]))
    mmlm_only_systems = sum(
        1
        for outcomes in system_outcomes.values()
        if any(outcomes.get("mmlm_hubo_qaoa", []))
        and not any(any(outcomes.get(arm, [])) for arm in CLASSICAL_ARMS)
    )

    family_summaries: dict[str, Any] = {}
    for family in FAMILIES:
        family_rows = [row for row in evaluation_rows if row["family"] == family]
        family_summaries[family] = {
            arm: _arm_summary(family_rows, arm)
            for arm in ALL_ARMS
        }

    return {
        "record": RECORD_NAME,
        "schema": SCHEMA,
        "generated_on": date.today().isoformat(),
        "purpose": (
            "Does the MMLM sparse-HUBO/Koopman-QAOA proposer contribute multi-family "
            "equation-support recovery under matched distinct-objective-fit budgets?"
        ),
        "scope": {
            "synthetic_systems_only": True,
            "fixed_library": list(oscillator_library().names),
            "equation_families": list(FAMILIES),
            "systems_per_family_requested": systems_per_family,
            "requested_systems": requested,
            "eligible_systems": eligible_count,
            "ineligible_systems": requested - eligible_count,
            "identifiability_gate": {
                "passed": gate_passed,
                "minimum_overall_eligible_fraction": 0.75,
                "minimum_eligible_per_family": 2,
            },
            "no_unseen_grammar_claim": True,
            "no_hardware_or_quantum_advantage_claim": True,
            "qed_001_preserved": True,
        },
        "protocol": {
            "protocol_path": "docs/PREREG-QED-002-MMLM-MULTISYSTEM.md",
            "data_seed_base": DATA_SEED_BASE,
            "search_seeds": list(search_seeds),
            "noise_level": NOISE_LEVEL,
            "dt": DT,
            "steps_per_trajectory": STEPS,
            "development_initial_conditions": [list(x) for x in DEVELOPMENT_INITIALS],
            "holdout_initial_conditions": [list(x) for x in HOLDOUT_INITIALS],
            "savgol_window": SAVGOL_WINDOW,
            "savgol_polyorder": SAVGOL_POLYORDER,
            "penalty_fraction_of_target_variance": PENALTY_FRACTION,
            "objective_fit_budget": budget,
            "bootstrap_samples": bootstrap_samples,
            "stability_replicates": STABILITY_REPLICATES,
            "mmlm": {
                "screened_top_k": MMLM_SCREENED_TOP_K,
                "qaoa_depth": MMLM_QAOA_DEPTH,
                "samples": MMLM_SHOTS,
                "implementation": "sparse cubic HUBO + classical statevector QAOA + Koopman angle warm-start + local refinement",
            },
            "arms": list(ALL_ARMS),
            "resource_fairness": (
                "equal distinct real-objective fits only; not equal total compute; wall time "
                "is measured; QAOA is simulated classically"
            ),
        },
        "primary_outcome": "APEDP referee status VALID and recovered=true",
        "arm_summary": summaries,
        "family_summary": family_summaries,
        "paired_mmlm_comparisons": comparisons,
        "mmlm_only_successful_blocks": mmlm_only_blocks,
        "mmlm_only_successful_systems": mmlm_only_systems,
        "cases": cases,
        "evaluation_rows": evaluation_rows,
        "runtime_seconds": float(time.perf_counter() - started),
        "reproducibility": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "source_sha256": _hash_files(),
        },
        "limitations": [
            "The equation library is fixed and contains every planted term; this is not out-of-grammar mechanism discovery.",
            "All systems are synthetic, dimensionless two-state ODEs; no experimental physical observations are used.",
            "Equal objective-fit budgets do not equalise all computation; simulated QAOA, angle search and matrix/statevector work can have different costs.",
            "The QAOA circuit is simulated on a classical statevector; no quantum hardware or quantum speedup is measured.",
            "The MMLM arm tested here is the sparse-HUBO/Koopman-QAOA proposer, not a general language model benchmark.",
            "A successful result on these finite synthetic families does not establish general STEM discovery or superiority over Claude/frontier models.",
            "QED-001's negative dense-QAOA result remains unchanged and is not pooled with this experiment.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "qed_002_mmlm_multisystem.json")
    parser.add_argument("--systems-per-family", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEARCH_SEEDS))
    parser.add_argument("--budget", type=int, default=OBJECTIVE_BUDGET)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    args = parser.parse_args(argv)

    record = run_benchmark(
        systems_per_family=args.systems_per_family,
        search_seeds=tuple(args.seeds),
        budget=args.budget,
        bootstrap_samples=args.bootstrap_samples,
    )
    record["reproducibility"]["command"] = (
        "python scripts/benchmark_qed_002_mmlm.py "
        f"--systems-per-family {args.systems_per_family} "
        f"--seeds {' '.join(map(str, args.seeds))} "
        f"--budget {args.budget} --bootstrap-samples {args.bootstrap_samples}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Eligible systems: {record['scope']['eligible_systems']}/"
        f"{record['scope']['requested_systems']}"
    )
    print(
        "Identifiability gate: "
        + ("PASS" if record["scope"]["identifiability_gate"]["passed"] else "FAIL")
    )
    for arm, summary in record["arm_summary"].items():
        print(
            f"{arm:20s} primary={summary['primary_successes']}/"
            f"{summary['evaluated_blocks']} full_cert="
            f"{summary['full_five_check_certificates']} "
            f"abstain={summary['abstentions']} fits={summary['mean_objective_fits']} "
            f"wall_s={summary['mean_wall_seconds']}"
        )
    for arm, comparison in record["paired_mmlm_comparisons"].items():
        print(
            f"MMLM vs {arm:20s} system_wins={comparison['mmlm_system_wins']} "
            f"system_losses={comparison['mmlm_system_losses']} ties={comparison['ties']} "
            f"p={comparison['one_sided_exact_p']:.6g} "
            f"Holm={comparison['holm_adjusted_p']:.6g}"
        )
    print(f"MMLM-only task/search-seed blocks: {record['mmlm_only_successful_blocks']}")
    print(f"MMLM-only successful systems: {record['mmlm_only_successful_systems']}")
    print(f"Raw record: {args.output}")
    return 0 if record["scope"]["identifiability_gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
