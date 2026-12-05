#!/usr/bin/env python3
"""Fresh-seed comparison of DQC trajectory equation discovery and classical controls."""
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

from apedp_dyn.qed.arms import (  # noqa: E402
    ABSTAINED,
    SEARCHED,
    ArmAbstained,
    ArmResult,
    boolean_gp,
    run_arm,
)
from apedp_dyn.qed.library import oscillator_library  # noqa: E402
from apedp_dyn.qed.objective import BudgetExhausted, SupportObjective  # noqa: E402
from apedp_dyn.qed.records import oracle_sweep  # noqa: E402
from apedp_dyn.qed.referee import VALID, adjudicate  # noqa: E402
from apedp_dyn.qed.tasks import DiscoveryTask  # noqa: E402
from apedp_mmlm.differentiable_qed import (  # noqa: E402
    DifferentiableQuantumTrajectoryEquationProposer,
)
from apedp_mmlm.quantum_discovery import (  # noqa: E402
    MMLMQEDProposer,
    MMLMQEDProposerV2,
)

RECORD = "dqc_qed_001_fresh_multisystem"
SCHEMA = "apedp.dqc.qed/1"
DATA_SEED_BASE = 20301205
SEARCH_SEEDS = (11, 29)
NOISE_LEVEL = 0.0015
DT = 0.015
STEPS = 240
SAVGOL_WINDOW = 21
SAVGOL_ORDER = 3
PENALTY_FRACTION = 0.00015
OBJECTIVE_BUDGET = 64
BOOTSTRAP_SAMPLES = 200
STABILITY_REPLICATES = 16
DQC_CONFIG = {
    "trajectory_count": 4,
    "trajectory_length": STEPS,
    "n_qubits": 3,
    "depth": 2,
    "fit_steps": 30,
    "batch_size": 64,
    "learning_rate": 0.04,
}
FOURIER_FEATURES = 64
FOURIER_RIDGE = 1e-5
DEVELOPMENT_INITIALS = (
    (2.3, -1.0),
    (-2.1, 1.3),
    (0.7, 2.1),
    (-1.3, -2.0),
)
HOLDOUT_INITIALS = (
    (1.7, -0.9),
    (-1.8, 1.0),
    (2.0, 1.4),
)
FAMILIES: dict[str, tuple[tuple[tuple[str, float], ...], ...]] = {
    "harmonic": (
        (("x", -1.32), ("v", -0.17)),
        (("x", -1.68), ("v", -0.11)),
        (("x", -0.82), ("v", -0.22)),
    ),
    "duffing": (
        (("x", -1.05), ("v", -0.13), ("x^3", -0.11)),
        (("x", -1.42), ("v", -0.16), ("x^3", -0.08)),
        (("x", -0.88), ("v", -0.19), ("x^3", -0.14)),
    ),
    "pendulum": (
        (("sin(x)", -1.32), ("v", -0.16)),
        (("sin(x)", -1.62), ("v", -0.12)),
        (("sin(x)", -1.02), ("v", -0.21)),
    ),
    "cubic_drag": (
        (("x", -1.26), ("v", -0.14), ("v^3", -0.030)),
        (("x", -1.52), ("v", -0.18), ("v^3", -0.022)),
        (("x", -0.91), ("v", -0.17), ("v^3", -0.044)),
    ),
    "cross_damping": (
        (("x", -1.24), ("v", -0.18), ("xv", -0.060)),
        (("x", -1.48), ("v", -0.14), ("xv", -0.046)),
        (("x", -0.98), ("v", -0.22), ("xv", -0.080)),
    ),
    "biased_oscillator": (
        (("1", 0.16), ("x", -1.25), ("v", -0.15)),
        (("1", -0.20), ("x", -1.46), ("v", -0.17)),
        (("1", 0.24), ("x", -1.02), ("v", -0.20)),
    ),
}
BASELINE_ARMS = (
    "random_restart",
    "boolean_gp",
    "genetic_algorithm",
    "mmlm_hubo_qaoa_v1",
    "mmlm_hubo_qaoa_v2",
    "classical_fourier_trajectory",
)
ARMS = (*BASELINE_ARMS, "dqc_trajectory")
FROZEN_FILES = (
    "docs/PREREG-DQC-QED-001-MULTISYSTEM.md",
    "scripts/benchmark_dqc_qed_001.py",
    "apedp_mmlm/differentiable_qed.py",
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
    seed = DATA_SEED_BASE + family_index * 100 + variant if data_seed is None else int(data_seed)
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
        name=f"dqc-qed-001/{family}/case-{variant + 1}",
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


class ClassicalFourierTrajectoryModel:
    """Fixed random-Fourier trajectory model with closed-form time derivatives."""

    def __init__(
        self,
        *,
        n_inputs: int = 3,
        feature_count: int = FOURIER_FEATURES,
        ridge: float = FOURIER_RIDGE,
        seed: int = 0,
    ) -> None:
        if n_inputs != 3:
            raise ValueError("trajectory model expects (time, x0, v0)")
        if isinstance(feature_count, bool) or not isinstance(feature_count, int) or feature_count < 1:
            raise ValueError("feature_count must be a positive integer")
        if not np.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and non-negative")
        self.n_inputs = n_inputs
        self.feature_count = feature_count
        self.ridge = float(ridge)
        rng = np.random.default_rng(seed)
        self.frequencies = rng.normal(0.0, 1.25, size=(n_inputs, feature_count))
        self.phases = rng.uniform(0.0, 2.0 * np.pi, size=feature_count)
        self.mean = np.zeros(n_inputs, dtype=float)
        self.scale = np.ones(n_inputs, dtype=float)
        self.coefficients = np.zeros(feature_count + 1, dtype=float)
        self._fitted = False
        self.fit_operations = 0

    def _matrix(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        if values.ndim == 1 and values.shape == (self.n_inputs,):
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != self.n_inputs:
            raise ValueError(f"expected a finite N x {self.n_inputs} input matrix")
        if not np.all(np.isfinite(values)):
            raise ValueError("inputs must be finite")
        return values

    def _features(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaled = (values - self.mean) / self.scale
        angles = scaled @ self.frequencies + self.phases
        features = np.column_stack((np.ones(values.shape[0]), np.cos(angles)))
        return scaled, features

    def fit(self, X: Any, y: Any) -> ClassicalFourierTrajectoryModel:
        values = self._matrix(X)
        target = np.asarray(y, dtype=float).reshape(-1)
        if len(target) != len(values) or len(target) < 2 or not np.all(np.isfinite(target)):
            raise ValueError("target must be finite and match at least two input rows")
        self.mean = np.mean(values, axis=0)
        self.scale = np.std(values, axis=0)
        self.scale = np.where(self.scale > 1e-9, self.scale, 1.0)
        _scaled, features = self._features(values)
        penalty = np.eye(features.shape[1], dtype=float) * self.ridge
        penalty[0, 0] = 0.0
        gram = features.T @ features + penalty
        rhs = features.T @ target
        try:
            self.coefficients = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            augmented = np.vstack((features, np.sqrt(self.ridge) * np.diag(np.r_[0.0, np.ones(self.feature_count)])))
            augmented_target = np.concatenate((target, np.zeros(self.feature_count + 1)))
            self.coefficients, *_ = np.linalg.lstsq(augmented, augmented_target, rcond=None)
        self._fitted = True
        self.fit_operations = int(len(values) * self.feature_count + self.feature_count**2)
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the Fourier trajectory model before prediction")
        values = self._matrix(X)
        _scaled, features = self._features(values)
        return features @ self.coefficients

    def predict_time_derivatives(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("fit the Fourier trajectory model before differentiating")
        values = self._matrix(X)
        scaled, features = self._features(values)
        angles = scaled @ self.frequencies + self.phases
        omega_t = self.frequencies[0] / self.scale[0]
        sine = np.sin(angles)
        cosine = np.cos(angles)
        weights = self.coefficients[1:]
        first = (-sine * omega_t[None, :]) @ weights
        second = (-cosine * (omega_t[None, :] ** 2)) @ weights
        return np.asarray(first, dtype=float), np.asarray(second, dtype=float)


class ClassicalFourierTrajectoryProposer:
    """Classical differentiable-function control with the same symbolic distillation."""

    def __init__(self, feature_count: int = FOURIER_FEATURES, ridge: float = FOURIER_RIDGE) -> None:
        self.feature_count = feature_count
        self.ridge = ridge

    def run_task(self, task: DiscoveryTask, *, seed: int = 0) -> ArmResult:
        started = time.perf_counter()
        if task.dev_states.shape != (4 * STEPS, 2):
            raise ValueError("Fourier trajectory proposer expects four complete development segments")
        times = np.tile(np.arange(STEPS, dtype=float) * task.dt, 4)
        starts = task.dev_states[np.arange(4, dtype=int) * STEPS]
        repeated_ics = np.repeat(starts, STEPS, axis=0)
        inputs = np.column_stack((times, repeated_ics))
        model = ClassicalFourierTrajectoryModel(
            feature_count=self.feature_count,
            ridge=self.ridge,
            seed=seed,
        ).fit(inputs, task.dev_states[:, 0])
        x_pred = model.predict(inputs)
        v_pred, acceleration_pred = model.predict_time_derivatives(inputs)
        predicted_states = np.column_stack((x_pred, v_pred))
        if not (
            np.all(np.isfinite(predicted_states))
            and np.all(np.isfinite(acceleration_pred))
        ):
            return ArmResult(
                arm="classical_fourier_trajectory",
                status=ABSTAINED,
                reason="Fourier trajectory regression produced non-finite states or derivatives",
                best=None,
                evaluations=0,
                budget=task.budget,
                seconds=time.perf_counter() - started,
                detail={"holdout_accessed": False, "fit_operations": model.fit_operations},
            )

        distillation = SupportObjective(
            task.library,
            task.library.design_matrix(predicted_states),
            acceleration_pred,
            penalty=task.penalty,
            budget=task.budget - 1,
        )
        detail: dict[str, Any] = {}
        try:
            detail = boolean_gp(distillation, np.random.default_rng(seed + 1))
            selected = distillation.best
        except (ArmAbstained, BudgetExhausted) as exc:
            return ArmResult(
                arm="classical_fourier_trajectory",
                status=ABSTAINED,
                reason=f"symbolic distillation refused: {exc}",
                best=None,
                evaluations=distillation.evaluations,
                budget=task.budget,
                seconds=time.perf_counter() - started,
                detail={
                    "holdout_accessed": False,
                    "fit_operations": model.fit_operations,
                    "distillation": detail,
                },
            )
        if selected is None:
            return ArmResult(
                arm="classical_fourier_trajectory",
                status=ABSTAINED,
                reason="symbolic distillation emitted no selected support",
                best=None,
                evaluations=distillation.evaluations,
                budget=task.budget,
                seconds=time.perf_counter() - started,
                detail={"holdout_accessed": False, "fit_operations": model.fit_operations},
            )

        observed = task.objective(budget=1).evaluate(selected.support)
        total_fits = distillation.evaluations + 1
        if total_fits > task.budget:
            raise AssertionError("Fourier proposer exceeded its objective-fit budget")
        return ArmResult(
            arm="classical_fourier_trajectory",
            status=SEARCHED,
            reason="",
            best=observed,
            evaluations=total_fits,
            budget=task.budget,
            seconds=time.perf_counter() - started,
            detail={
                "proposer": "classical random-Fourier trajectory regression + Boolean-GP distillation",
                "feature_count": self.feature_count,
                "ridge": self.ridge,
                "fit_operations": model.fit_operations,
                "distillation_fits": int(distillation.evaluations),
                "observed_data_refit_fits": 1,
                "final_coefficient_target": "original observed development acceleration",
                "holdout_accessed": False,
            },
        )


def _arm_result(name: str, task: DiscoveryTask, seed: int) -> ArmResult:
    if name == "dqc_trajectory":
        return DifferentiableQuantumTrajectoryEquationProposer(**DQC_CONFIG).run_task(
            task,
            seed=seed,
            budget=task.budget,
        )
    if name == "classical_fourier_trajectory":
        return ClassicalFourierTrajectoryProposer().run_task(task, seed=seed)
    if name == "mmlm_hubo_qaoa_v1":
        return MMLMQEDProposer().run_task(task, seed=seed)
    if name == "mmlm_hubo_qaoa_v2":
        return MMLMQEDProposerV2().run_task(task, seed=seed)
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
    result = _arm_result(name, task, seed)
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
        "dqc_fit": result.detail.get("dqc_fit"),
        "trajectory_prediction_diagnostics": result.detail.get("trajectory_prediction_diagnostics"),
        "model_fit_operations": result.detail.get("fit_operations"),
        "holdout_accessed_by_proposer": result.detail.get("holdout_accessed", False),
    })


def _summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    selected = [row for row in rows if row["arm"] == arm]
    statuses: dict[str, int] = defaultdict(int)
    for row in selected:
        statuses[row["status"]] += 1
    return {
        "arm": arm,
        "blocks": len(selected),
        "strict_successes": sum(bool(row["strict_success"]) for row in selected),
        "valid_and_recovered": sum(bool(row["valid_and_recovered"]) for row in selected),
        "full_five_check_certificates": sum(bool(row["full_five_check_certificate"]) for row in selected),
        "abstentions": statuses.get("ABSTAIN", 0),
        "alternatives": statuses.get("ALTERNATIVE", 0),
        "invalid": statuses.get("INVALID", 0),
        "mean_objective_fits": float(np.mean([row["objective_fits"] for row in selected])) if selected else None,
        "mean_wall_seconds": float(np.mean([row["wall_seconds"] for row in selected])) if selected else None,
    }


def _paired_system_comparison(rows: list[dict[str, Any]], baseline: str) -> dict[str, Any]:
    by_system: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_system[row["task_id"]][row["arm"]].append(bool(row["strict_success"]))
    wins = losses = ties = 0
    deltas: list[float] = []
    for outcomes in by_system.values():
        dqc_outcomes = outcomes.get("dqc_trajectory", [])
        baseline_outcomes = outcomes.get(baseline, [])
        if not dqc_outcomes or not baseline_outcomes:
            continue
        delta = float(np.mean(dqc_outcomes) - np.mean(baseline_outcomes))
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
        "dqc_system_wins": wins,
        "dqc_system_losses": losses,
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
            case = {
                "task_id": task.name,
                "family": family,
                "variant": variant,
                "data_seed": data_seed,
                "development_rows": int(len(task.dev_states)),
                "holdout_rows": int(len(task.holdout_states)),
                "planted_support": list(task.truth_names),
                "planted_coefficients": list(task.truth_coefficients),
                "penalty": float(task.penalty),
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
    identifiability_gate = (
        eligible_count >= math.ceil(0.75 * requested_count)
        and all(eligible_by_family.get(family, 0) >= 2 for family in FAMILIES)
    )
    summaries = {arm: _summary(rows, arm) for arm in ARMS}
    comparisons = {arm: _paired_system_comparison(rows, arm) for arm in BASELINE_ARMS}
    adjusted = _holm_adjust(
        {arm: result["one_sided_exact_p"] for arm, result in comparisons.items()}
    )
    for arm, result in comparisons.items():
        result["holm_adjusted_p"] = adjusted[arm]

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
                "passed": identifiability_gate,
                "required_fraction": 0.75,
                "required_per_family": 2,
            },
            "fixed_term_library": list(oscillator_library().names),
            "synthetic_only": True,
            "fresh_seed_and_initial_condition_family": True,
        },
        "protocol": {
            "path": "docs/PREREG-DQC-QED-001-MULTISYSTEM.md",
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
            "dqc": dict(DQC_CONFIG),
            "classical_fourier_control": {
                "features": FOURIER_FEATURES,
                "ridge": FOURIER_RIDGE,
                "derivatives": "closed-form analytic derivatives of the fitted Fourier expansion",
            },
            "arms": list(ARMS),
            "resource_accounting": (
                "objective-fit budgets matched; all other compute is measured separately; "
                "DQC is exact classical statevector simulation"
            ),
        },
        "primary_outcome": "VALID + exact support + all five APEDP referee checks passed",
        "secondary_outcome": "VALID + exact support (historical QED convention)",
        "arm_summary": summaries,
        "family_summary": family_summary,
        "paired_dqc_comparisons": comparisons,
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
            "The library contains every planted term; no out-of-grammar mechanism discovery is tested.",
            "All problems are synthetic dimensionless two-state ODEs; no laboratory observations are used.",
            "DQC is simulated through APEDP StatevectorBackend; no physical quantum device or quantum advantage is measured.",
            "The random-Fourier model is one transparent classical control, not an exhaustive search over classical function approximators.",
            "Equal objective-fit budgets do not equalise model-training compute; wall time and internal work proxies are reported.",
            "The strict five-check outcome is conservative; historical VALID + exact support is retained as a secondary endpoint.",
            "No result establishes P versus BQP, broad STEM discovery, or performance against frontier language models.",
        ],
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dqc_qed_001_multisystem.json")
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
        "python scripts/benchmark_dqc_qed_001.py "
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
            f"{arm:30s} strict={summary['strict_successes']}/"
            f"{summary['blocks']} secondary={summary['valid_and_recovered']} "
            f"certificates={summary['full_five_check_certificates']} "
            f"fits={summary['mean_objective_fits']} wall_s={summary['mean_wall_seconds']}"
        )
    for baseline, comparison in record["paired_dqc_comparisons"].items():
        print(
            f"DQC vs {baseline:30s} wins={comparison['dqc_system_wins']} "
            f"losses={comparison['dqc_system_losses']} ties={comparison['ties']} "
            f"p={comparison['one_sided_exact_p']:.6g} "
            f"Holm={comparison['holm_adjusted_p']:.6g}"
        )
    print(f"Raw record: {args.output}")
    return 0 if record["scope"]["identifiability_gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
