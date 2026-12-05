#!/usr/bin/env python3
"""Frozen matched-capacity DQC versus classical trajectory equation benchmark."""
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
from apedp_mmlm.classical_qed import RandomFourierTrajectoryEquationProposer  # noqa: E402
from apedp_mmlm.differentiable_qed import DifferentiableQuantumTrajectoryEquationProposer  # noqa: E402
from apedp_mmlm.quantum_discovery import MMLMQEDProposerV2  # noqa: E402

RECORD = "qed_003_dqc_classical_trajectory_control"
SCHEMA = "qed.dqc.rff.multisystem/1"
DATA_SEED_BASE = 20261206
SEARCH_SEEDS = (101, 202)
NOISE = 0.0015
DT = 0.015
STEPS = 240
SAVGOL_WINDOW = 21
SAVGOL_POLYORDER = 3
PENALTY_FRACTION = 0.00015
BUDGET = 64
BOOTSTRAP = 200
STABILITY = 16
TRAJECTORY_COUNT = 4
DQC_CONFIG = {"n_qubits": 3, "depth": 2, "fit_steps": 16, "batch_size": 32, "learning_rate": 0.04}
RFF_CONFIG = {"n_features": 7, "gamma": 0.75, "ridge": 1e-4}
DQC_PARAMS = DQC_CONFIG["n_qubits"] * DQC_CONFIG["depth"] + 2
RFF_PARAMS = RFF_CONFIG["n_features"] + 1
DEV_IC = ((2.1, 0.2), (-1.8, 0.9), (0.5, -1.7), (-2.2, -0.7))
HOLD_IC = ((1.3, 1.9), (-2.4, 0.2), (0.2, -2.0))
FAMILIES: dict[str, tuple[tuple[tuple[str, float], ...], ...]] = {
    "harmonic": (
        (("x", -1.25), ("v", -0.17)),
        (("x", -1.45), ("v", -0.12)),
        (("x", -0.88), ("v", -0.20)),
    ),
    "duffing": (
        (("x", -1.15), ("v", -0.14), ("x^3", -0.075)),
        (("x", -1.32), ("v", -0.16), ("x^3", -0.085)),
        (("x", -0.94), ("v", -0.18), ("x^3", -0.11)),
    ),
    "pendulum": (
        (("sin(x)", -1.28), ("v", -0.14)),
        (("sin(x)", -1.50), ("v", -0.10)),
        (("sin(x)", -1.00), ("v", -0.17)),
    ),
    "cubic_drag": (
        (("x", -1.20), ("v", -0.12), ("v^3", -0.020)),
        (("x", -1.42), ("v", -0.16), ("v^3", -0.025)),
        (("x", -0.96), ("v", -0.15), ("v^3", -0.035)),
    ),
    "cross_damping": (
        (("x", -1.20), ("v", -0.13), ("xv", -0.045)),
        (("x", -1.38), ("v", -0.16), ("xv", -0.040)),
        (("x", -0.98), ("v", -0.18), ("xv", -0.060)),
    ),
    "biased_oscillator": (
        (("1", 0.12), ("x", -1.18), ("v", -0.13)),
        (("1", -0.16), ("x", -1.36), ("v", -0.15)),
        (("1", 0.20), ("x", -0.92), ("v", -0.18)),
    ),
}
DQC_ARM, RFF_ARM, MMLM_ARM = "dqc_trajectory", "rff_trajectory", "mmlm_qed_v2"
DIRECT_ARMS = ("boolean_gp", "random_restart")
ARMS_TO_RUN = (DQC_ARM, RFF_ARM, *DIRECT_ARMS, MMLM_ARM)
FROZEN_FILES = (
    "docs/PREREG-QED-003-DQC-CLASSICAL-TRAJECTORY-CONTROL.md",
    "scripts/benchmark_qed_003_dqc_classical.py",
    "apedp_mmlm/classical_qed.py",
    "apedp_mmlm/differentiable_qed.py",
    "apedp_mmlm/quantum_discovery.py",
    "apedp_dyn/qed/arms.py",
    "apedp_dyn/qed/library.py",
    "apedp_dyn/qed/objective.py",
    "apedp_dyn/qed/records.py",
    "apedp_dyn/qed/referee.py",
    "apedp_dyn/qed/tasks.py",
)


def _rhs(s: np.ndarray, library: Any, support: tuple[int, ...], coef: tuple[float, ...]) -> np.ndarray:
    values = library.design_matrix(np.asarray(s, dtype=float).reshape(1, -1))[0]
    return np.asarray([float(s[1]), float(values[list(support)] @ np.asarray(coef))])


def _integrate(initial: tuple[float, float], library: Any,
               support: tuple[int, ...], coef: tuple[float, ...]) -> np.ndarray:
    out = np.empty((STEPS, 2), dtype=float)
    out[0] = initial
    for i in range(STEPS - 1):
        z = out[i]
        k1 = _rhs(z, library, support, coef)
        k2 = _rhs(z + DT / 2 * k1, library, support, coef)
        k3 = _rhs(z + DT / 2 * k2, library, support, coef)
        k4 = _rhs(z + DT * k3, library, support, coef)
        nxt = z + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(nxt)) or float(np.max(np.abs(nxt))) > 1e4:
            raise ValueError(f"simulated trajectory diverged at row {i + 1}")
        out[i + 1] = nxt
    return out


def _observe(clean: np.ndarray, scales: np.ndarray,
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    observed = clean + rng.normal(0.0, NOISE * scales, clean.shape)
    derivative = savgol_filter(
        observed[:, 1], SAVGOL_WINDOW, SAVGOL_POLYORDER,
        deriv=1, delta=DT, mode="interp",
    )
    return observed, np.asarray(derivative, dtype=float)


def build_task(family: str, variant: int, *, data_seed: int | None = None,
               budget: int = BUDGET) -> DiscoveryTask:
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family!r}")
    if not 0 <= variant < 3:
        raise IndexError("variant must be 0, 1, or 2")
    family_index = tuple(FAMILIES).index(family)
    seed = DATA_SEED_BASE + family_index * 100 + variant if data_seed is None else int(data_seed)
    lib = oscillator_library()
    named = FAMILIES[family][variant]
    by_name = {name: float(value) for name, value in named}
    support = tuple(sorted(lib.index_of(name) for name, _ in named))
    coef = tuple(by_name[lib.names[i]] for i in support)

    clean_dev = [_integrate(ic, lib, support, coef) for ic in DEV_IC]
    scales = np.maximum(np.std(np.concatenate(clean_dev, axis=0), axis=0), 0.15)
    dev_rng = np.random.default_rng(seed)
    dev_states, dev_targets = [], []
    for trajectory in clean_dev:
        states, target = _observe(trajectory, scales, dev_rng)
        dev_states.append(states)
        dev_targets.append(target)

    clean_hold = _integrate(HOLD_IC[variant], lib, support, coef)
    hold_states, hold_target = _observe(clean_hold, scales, np.random.default_rng(seed + 7919))
    all_states = np.concatenate(dev_states, axis=0)
    all_target = np.concatenate(dev_targets, axis=0)
    penalty = PENALTY_FRACTION * max(float(np.var(all_target)), 1e-10)
    return DiscoveryTask(
        name=f"qed-003/{family}/case-{variant + 1}",
        library=lib,
        dev_states=all_states,
        dev_target=all_target,
        holdout_states=hold_states,
        holdout_target=hold_target,
        dt=DT,
        discovered=1,
        kinematic_pairs=((0, 1),),
        truth_support=support,
        truth_coefficients=coef,
        penalty=penalty,
        budget=budget,
        noise_level=NOISE,
        seed=seed,
        derivation=f"new synthetic coefficient/initial-condition family: {family}, setting {variant + 1}",
    )


def _safe(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return _safe(v.tolist())
    if isinstance(v, np.generic):
        return _safe(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _hashes() -> dict[str, str]:
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FROZEN_FILES}


def _run_arm(name: str, task: DiscoveryTask, seed: int) -> ArmResult:
    if name == DQC_ARM:
        return DifferentiableQuantumTrajectoryEquationProposer(
            trajectory_count=TRAJECTORY_COUNT, trajectory_length=STEPS, **DQC_CONFIG
        ).run_task(task, seed=seed, budget=task.budget)
    if name == RFF_ARM:
        return RandomFourierTrajectoryEquationProposer(
            trajectory_count=TRAJECTORY_COUNT, trajectory_length=STEPS, **RFF_CONFIG
        ).run_task(task, seed=seed, budget=task.budget)
    if name == MMLM_ARM:
        return MMLMQEDProposerV2().run_task(task, seed=seed)
    return run_arm(name, task, seed=seed)


def _evaluate(name: str, task: DiscoveryTask, seed: int) -> dict[str, Any]:
    result = _run_arm(name, task, seed)
    if result.evaluations > task.budget:
        raise AssertionError(f"{name} exceeded the {task.budget}-fit cap")
    decision = adjudicate(
        task, result, seed=task.seed * 1_000_003 + seed,
        bootstrap_samples=BOOTSTRAP, stability_replicates=STABILITY,
    ).as_dict()
    detail = dict(result.detail)
    dqc_evals = None
    if name == DQC_ARM:
        dqc_evals = detail.get("dqc_fit", {}).get("statevector_evaluations_total")
    rff_feature_rows = None
    if name == RFF_ARM:
        rff_feature_rows = detail.get("rff_fit", {}).get("feature_rows_evaluated_total")
    formula = (
        task.render(result.best.support, result.best.coefficients)
        if result.best is not None else None
    )
    return {
        "arm": name, "task_id": task.name, "family": task.name.split("/")[1],
        "data_seed": task.seed, "search_seed": int(seed),
        "status": decision["status"], "recovered": bool(decision["recovered"]),
        "primary_success": decision["status"] == VALID and bool(decision["recovered"]),
        "full_five_check_certificate": bool(decision["checks"])
        and all(bool(c["passed"]) for c in decision["checks"]),
        "support": list(decision["support"]),
        "formula": formula,
        "coefficients": list(decision["coefficients"]),
        "holdout_r2": decision["holdout_r2"],
        "checks": decision["checks"],
        "adjudication": decision,
        "search": result.as_dict(task.library),
        "objective_fits": int(result.evaluations),
        "objective_fit_budget": int(result.budget),
        "statevector_evaluations": dqc_evals,
        "rff_feature_rows_evaluated": rff_feature_rows,
        "model_trainable_parameters": DQC_PARAMS if name == DQC_ARM else RFF_PARAMS if name == RFF_ARM else None,
        "model_diagnostics": detail.get("trajectory_prediction_diagnostics") or detail.get("trajectory_diagnostics"),
        "wall_seconds": float(result.seconds),
    }


def _comparison(rows: list[dict[str, Any]], baseline: str) -> dict[str, Any]:
    blocks: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        blocks[row["task_id"]][row["arm"]].append(bool(row["primary_success"]))
    wins = losses = ties = 0
    deltas = []
    for outcomes in blocks.values():
        a, b = outcomes.get(DQC_ARM, []), outcomes.get(baseline, [])
        if not a or not b:
            continue
        diff = float(np.mean(a) - np.mean(b))
        deltas.append(diff)
        if diff > 0:
            wins += 1
        elif diff < 0:
            losses += 1
        else:
            ties += 1
    n = wins + losses
    p = float(binomtest(wins, n, 0.5, alternative="greater").pvalue) if n else 1.0
    return {
        "baseline": baseline, "paired_systems": wins + losses + ties,
        "dqc_system_wins": wins, "dqc_system_losses": losses, "ties": ties,
        "mean_system_success_rate_difference": float(np.mean(deltas)) if deltas else None,
        "one_sided_exact_p": p,
    }


def _holm(values: dict[str, float]) -> dict[str, float]:
    order = sorted(values, key=values.get)
    running = 0.0
    out = {}
    for i, key in enumerate(order):
        running = max(running, min(1.0, values[key] * (len(order) - i)))
        out[key] = running
    return out


def _summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    chosen = [r for r in rows if r["arm"] == arm]
    statuses: dict[str, int] = defaultdict(int)
    for r in chosen:
        statuses[r["status"]] += 1
    sv = [r["statevector_evaluations"] for r in chosen if r["statevector_evaluations"] is not None]
    rff_rows = [r["rff_feature_rows_evaluated"] for r in chosen if r["rff_feature_rows_evaluated"] is not None]
    return {
        "evaluated_blocks": len(chosen),
        "primary_successes": sum(bool(r["primary_success"]) for r in chosen),
        "exact_support_recoveries": sum(bool(r["recovered"]) for r in chosen),
        "full_five_check_certificates": sum(bool(r["full_five_check_certificate"]) for r in chosen),
        "alternatives": statuses["ALTERNATIVE"], "invalid": statuses["INVALID"],
        "abstentions": statuses["ABSTAIN"],
        "mean_objective_fits": float(np.mean([r["objective_fits"] for r in chosen])) if chosen else None,
        "mean_statevector_evaluations": float(np.mean(sv)) if sv else None,
        "mean_rff_feature_rows_evaluated": float(np.mean(rff_rows)) if rff_rows else None,
        "mean_wall_seconds": float(np.mean([r["wall_seconds"] for r in chosen])) if chosen else None,
    }


def run_benchmark(*, systems_per_family: int = 3,
                  search_seeds: tuple[int, ...] = SEARCH_SEEDS,
                  budget: int = BUDGET) -> dict[str, Any]:
    if not 1 <= systems_per_family <= 3:
        raise ValueError("systems_per_family must be between 1 and 3")
    if not search_seeds:
        raise ValueError("at least one search seed is required")
    if budget < 32:
        raise ValueError("budget must be at least 32 for MMLM QED V2")
    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    eligible_by_family: dict[str, int] = defaultdict(int)

    for family in FAMILIES:
        for variant in range(systems_per_family):
            data_seed = DATA_SEED_BASE + tuple(FAMILIES).index(family) * 100 + variant
            task = build_task(family, variant, data_seed=data_seed, budget=budget)
            oracle = oracle_sweep(task)
            eligible = bool(oracle.get("agrees_with_truth")) and float(oracle.get("margin", 0.0)) > 0.0
            case = {
                "task_id": task.name, "family": family, "variant": variant,
                "data_seed": data_seed, "development_rows": int(task.dev_states.shape[0]),
                "holdout_rows": int(task.holdout_states.shape[0]),
                "planted_support": list(task.truth_names),
                "planted_coefficients": list(task.truth_coefficients),
                "penalty": float(task.penalty), "oracle_eligible": eligible,
                "oracle": oracle, "arm_rows": [],
            }
            if eligible:
                eligible_by_family[family] += 1
                for seed in search_seeds:
                    for arm in ARMS_TO_RUN:
                        row = _evaluate(arm, task, seed)
                        rows.append(row)
                        case["arm_rows"].append(row)
            else:
                case["ineligibility_reason"] = (
                    "development-only exhaustive support oracle did not uniquely select the planted support"
                )
            cases.append(case)

    requested = systems_per_family * len(FAMILIES)
    eligible_count = sum(bool(c["oracle_eligible"]) for c in cases)
    gate = eligible_count >= math.ceil(0.75 * requested) and all(
        eligible_by_family.get(family, 0) >= 2 for family in FAMILIES
    )
    comparators = (RFF_ARM, "boolean_gp", "random_restart", MMLM_ARM)
    comparisons = {name: _comparison(rows, name) for name in comparators}
    adjusted = _holm({name: row["one_sided_exact_p"] for name, row in comparisons.items()})
    for name in comparisons:
        comparisons[name]["holm_adjusted_p"] = adjusted[name]
    dqc_summary = _summary(rows, DQC_ARM)
    rff_summary = _summary(rows, RFF_ARM)
    dqc_bad_rate = (
        (dqc_summary["alternatives"] + dqc_summary["invalid"]) / dqc_summary["evaluated_blocks"]
        if dqc_summary["evaluated_blocks"] else 1.0
    )
    rff_bad_rate = (
        (rff_summary["alternatives"] + rff_summary["invalid"]) / rff_summary["evaluated_blocks"]
        if rff_summary["evaluated_blocks"] else 1.0
    )
    dqc_vs_rff = comparisons[RFF_ARM]
    superiority_criterion = bool(
        dqc_vs_rff["dqc_system_wins"] > dqc_vs_rff["dqc_system_losses"]
        and dqc_vs_rff["holm_adjusted_p"] < 0.05
        and dqc_bad_rate <= rff_bad_rate
    )
    family_summaries = {}
    for family in FAMILIES:
        group = [r for r in rows if r["family"] == family]
        family_summaries[family] = {arm: _summary(group, arm) for arm in ARMS_TO_RUN}

    return {
        "record": RECORD, "schema": SCHEMA, "generated_on": date.today().isoformat(),
        "status": "MEASURED_RESULT",
        "scope": {
            "requested_systems": requested, "eligible_systems": eligible_count,
            "ineligible_systems": requested - eligible_count,
            "eligible_per_family": dict(eligible_by_family),
            "identifiability_gate_passed": bool(gate),
            "fixed_library_contains_all_planted_terms": True,
            "new_seed_family": True, "new_initial_conditions": True,
        },
        "primary_outcome": "APEDP referee status VALID and exact planted support recovered",
        "model_capacity": {
            "dqc_trainable_parameters": DQC_PARAMS,
            "rff_trainable_parameters": RFF_PARAMS,
            "capacity_matched": DQC_PARAMS == RFF_PARAMS,
            "dqc": DQC_CONFIG, "rff": RFF_CONFIG,
        },
        "protocol": {
            "path": "docs/PREREG-QED-003-DQC-CLASSICAL-TRAJECTORY-CONTROL.md",
            "data_seed_base": DATA_SEED_BASE, "search_seeds": list(search_seeds),
            "noise": NOISE, "dt": DT, "steps": STEPS,
            "development_initial_conditions": [list(x) for x in DEV_IC],
            "holdout_initial_conditions": [list(x) for x in HOLD_IC],
            "objective_fit_budget": budget, "bootstrap": BOOTSTRAP, "stability": STABILITY,
            "arms": list(ARMS_TO_RUN),
            "resource_fairness": (
                "equal learned-parameter count and symbolic objective-fit cap; "
                "different execution work reported separately; DQC uses classical statevector"
            ),
        },
        "arm_summary": {arm: _summary(rows, arm) for arm in ARMS_TO_RUN},
        "family_summary": family_summaries,
        "dqc_paired_system_comparisons": comparisons,
        "dqc_vs_rff_false_or_alternative_rate": dqc_bad_rate,
        "rff_false_or_alternative_rate": rff_bad_rate,
        "dqc_superiority_criterion_met": superiority_criterion,
        "cases": cases, "evaluation_rows": rows,
        "runtime_seconds": float(time.perf_counter() - start),
        "reproducibility": {
            "python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "source_sha256": _hashes(),
        },
        "limitations": [
            "All systems are synthetic dimensionless two-state ODEs; no physical measurements are used.",
            "All planted terms lie in the ten-term library; this is not out-of-grammar mechanism discovery.",
            "The DQC runs on exact classical statevector simulation, not quantum hardware.",
            "Equal learned parameter counts and symbolic fit budgets do not equalise all computation; statevector evaluations and wall time are separate.",
            "RFF is one matched-capacity classical control, not an exhaustive classical function-approximation baseline.",
            "A DQC win here would not establish quantum advantage, P != BQP, or general scientific discovery.",
            "QED-001 and QED-002 are preserved and not pooled with QED-003.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "qed_003_dqc_classical_control.json")
    parser.add_argument("--systems-per-family", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEARCH_SEEDS))
    parser.add_argument("--budget", type=int, default=BUDGET)
    args = parser.parse_args(argv)
    record = run_benchmark(
        systems_per_family=args.systems_per_family,
        search_seeds=tuple(args.seeds),
        budget=args.budget,
    )
    record["command"] = (
        "python scripts/benchmark_qed_003_dqc_classical.py "
        f"--systems-per-family {args.systems_per_family} --seeds "
        f"{' '.join(map(str, args.seeds))} --budget {args.budget}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_safe(record), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Identifiable systems: {record['scope']['eligible_systems']}/"
        f"{record['scope']['requested_systems']}"
    )
    print("Identifiability gate:", "PASS" if record["scope"]["identifiability_gate_passed"] else "FAIL")
    for arm, summary in record["arm_summary"].items():
        print(
            f"{arm:22s} primary={summary['primary_successes']}/{summary['evaluated_blocks']} "
            f"certificates={summary['full_five_check_certificates']} "
            f"fits={summary['mean_objective_fits']} statevectors={summary['mean_statevector_evaluations']} "
            f"wall_s={summary['mean_wall_seconds']}"
        )
    for arm, comparison in record["dqc_paired_system_comparisons"].items():
        print(
            f"DQC vs {arm:22s} wins={comparison['dqc_system_wins']} "
            f"losses={comparison['dqc_system_losses']} ties={comparison['ties']} "
            f"p={comparison['one_sided_exact_p']:.6g} Holm={comparison['holm_adjusted_p']:.6g}"
        )
    print("Raw record:", args.output)
    return 0 if record["scope"]["identifiability_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
