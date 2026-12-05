"""Held-out synthetic test of active measurement selection for ODE rival identification.

This is conditional identification: the true law is guaranteed to be among two
supplied rivals. It is not an end-to-end equation-discovery benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from scipy.stats import binomtest

from apedp_dyn.ode.active_design import select_active_points, select_random_points

SEED = 20261207
SYSTEMS = 32
REPLICATES = 100
NOISE_LEVELS = (0.01, 0.05)
OBSERVATIONS = 8
FOLLOW_UPS = 8
CLOUD_SIZE = 4096
TRUST_RADIUS = 0.75
JITTER_SCALE = 0.5
MIN_SEPARATION = 0.15


def _case(rng: np.random.Generator, index: int) -> dict[str, Any]:
    """Draw one held-out scalar dynamical law and a nearby false rival."""
    x = sp.Symbol("x")
    a = float(rng.uniform(0.8, 1.6))
    b = float(rng.uniform(-0.6, -0.2))
    center = float(rng.choice((-1.0, 1.0)) * rng.uniform(0.08, 0.20))
    width = float(rng.uniform(0.02, 0.05))
    kind = index % 3
    if kind == 0:
        family, feature = "cubic", x**3
        delta = float(rng.uniform(0.01, 0.05))
    elif kind == 1:
        family, feature = "transcendental", sp.sin(3 * x) - 3 * x
        delta = float(rng.uniform(0.002, 0.012))
    else:
        family, feature = "rational", x**3 / (1 + x**2)
        delta = float(rng.uniform(0.01, 0.05))
    truth = sp.expand(a * x + b * x**2)
    decoy = sp.expand(truth + delta * feature)
    return {
        "id": index,
        "family": family,
        "truth": truth,
        "decoy": decoy,
        "observed": np.linspace(center - width, center + width, OBSERVATIONS)[:, None],
    }


def _values(expression: sp.Expr, states: np.ndarray) -> np.ndarray:
    fn = sp.lambdify(sp.Symbol("x"), expression, "numpy")
    values = np.asarray(fn(np.asarray(states, dtype=float).reshape(-1)), dtype=float)
    return values.reshape(-1)


def _choose(
    truth: sp.Expr, decoy: sp.Expr, states: np.ndarray, measured: np.ndarray
) -> bool:
    """Return whether pooled noisy observations select the true candidate by squared error."""
    true_error = float(np.mean((measured - _values(truth, states)) ** 2))
    decoy_error = float(np.mean((measured - _values(decoy, states)) ** 2))
    return true_error <= decoy_error


def _sign_test(wins: int, losses: int) -> float:
    total = wins + losses
    return float(binomtest(wins, total, 0.5).pvalue) if total else 1.0


def run_benchmark(
    *,
    seed: int = SEED,
    n_systems: int = SYSTEMS,
    replicates: int = REPLICATES,
) -> dict[str, Any]:
    """Run paired baseline/active/random tests, treating systems as independent clusters."""
    if n_systems < 6 or replicates < 1:
        raise ValueError("use at least six systems and one noise replicate")
    generator = np.random.default_rng(seed)
    cases = [_case(generator, i) for i in range(n_systems)]
    summaries: dict[str, Any] = {}

    for noise_level in NOISE_LEVELS:
        baseline_total = active_total = random_total = 0
        active_wins = random_wins = ties = 0
        gap_ratios: list[float] = []
        support_distances: list[float] = []
        system_rows: list[dict[str, Any]] = []

        for case in cases:
            truth, decoy = case["truth"], case["decoy"]
            observed = case["observed"]
            observed_1d = observed[:, 0]
            true_observed = _values(truth, observed_1d)
            noise_sd = noise_level * float(np.std(true_observed))
            if not np.isfinite(noise_sd) or noise_sd <= 0:
                raise RuntimeError(f"invalid noise scale for system {case['id']}")

            selection_seed = seed + int(case["id"]) * 7919
            rivals = [truth, decoy]
            active = select_active_points(
                rivals, ["x"], observed, noise_sd=noise_sd, count=FOLLOW_UPS,
                cloud_size=CLOUD_SIZE, seed=selection_seed,
                trust_radius=TRUST_RADIUS, jitter_scale=JITTER_SCALE,
                min_separation=MIN_SEPARATION,
            )
            random = select_random_points(
                rivals, ["x"], observed, count=FOLLOW_UPS,
                cloud_size=CLOUD_SIZE, seed=selection_seed,
                trust_radius=TRUST_RADIUS, jitter_scale=JITTER_SCALE,
                min_separation=MIN_SEPARATION,
            )
            if len(active) != FOLLOW_UPS or len(random) != FOLLOW_UPS:
                raise RuntimeError(f"system {case['id']}: incomplete matched measurement batches")
            active_x = np.asarray([point.point[0] for point in active])
            random_x = np.asarray(random, dtype=float).reshape(-1)
            support = [point.support_distance for point in active]
            if max(support) > TRUST_RADIUS + 1e-12:
                raise RuntimeError(f"system {case['id']}: active point outside support region")
            support_distances.extend(support)
            active_gap = float(np.mean(np.abs(_values(truth, active_x) - _values(decoy, active_x))))
            random_gap = float(np.mean(np.abs(_values(truth, random_x) - _values(decoy, random_x))))
            gap_ratios.append(active_gap / max(random_gap, 1e-300))

            system_base = system_active = system_random = 0
            for replicate in range(replicates):
                trial_seed = seed + int(case["id"]) * 100_003 + int(noise_level * 1000) * 1_000_000 + replicate
                rng = np.random.default_rng(trial_seed)
                initial_y = true_observed + rng.normal(0.0, noise_sd, len(observed))
                follow_up_noise = rng.normal(0.0, noise_sd, FOLLOW_UPS)
                active_y = _values(truth, active_x) + follow_up_noise
                random_y = _values(truth, random_x) + follow_up_noise

                system_base += int(_choose(truth, decoy, observed_1d, initial_y))
                system_active += int(
                    _choose(truth, decoy, np.concatenate([observed_1d, active_x]),
                            np.concatenate([initial_y, active_y]))
                )
                system_random += int(
                    _choose(truth, decoy, np.concatenate([observed_1d, random_x]),
                            np.concatenate([initial_y, random_y]))
                )

            base_accuracy = system_base / replicates
            active_accuracy = system_active / replicates
            random_accuracy = system_random / replicates
            baseline_total += system_base
            active_total += system_active
            random_total += system_random
            if active_accuracy > random_accuracy:
                active_wins += 1
            elif random_accuracy > active_accuracy:
                random_wins += 1
            else:
                ties += 1
            system_rows.append({
                "system": case["id"], "family": case["family"],
                "baseline_accuracy": base_accuracy,
                "active_accuracy": active_accuracy,
                "random_accuracy": random_accuracy,
            })

        active_p = _sign_test(active_wins, random_wins)
        summary = {
            "noise_fraction": noise_level,
            "systems": n_systems,
            "replicates_per_system": replicates,
            "trials": n_systems * replicates,
            "baseline_accuracy": baseline_total / (n_systems * replicates),
            "active_accuracy": active_total / (n_systems * replicates),
            "random_accuracy": random_total / (n_systems * replicates),
            "active_minus_random_percentage_points": 100.0 * (active_total - random_total) / (n_systems * replicates),
            "active_minus_baseline_percentage_points": 100.0 * (active_total - baseline_total) / (n_systems * replicates),
            "paired_systems_active_wins": active_wins,
            "paired_systems_random_wins": random_wins,
            "paired_systems_ties": ties,
            "paired_system_sign_test_p": active_p,
            "mean_active_to_random_rival_gap_ratio": float(np.mean(gap_ratios)),
            "max_active_support_distance": float(max(support_distances)),
            "active_beats_random": active_total > random_total and active_p < 0.05,
            "active_not_worse_than_baseline": active_total >= baseline_total,
            "per_system": system_rows,
        }
        summaries[f"noise_{noise_level:g}"] = summary

    primary = summaries["noise_0.01"]
    secondary = summaries["noise_0.05"]
    return {
        "benchmark": "OVERMIND-X-ACTIVE-DESIGN-002",
        "seed": seed,
        "method": "paired conditional rival identification on generated ODE systems",
        "scope_warning": (
            "The true law is guaranteed to be one of two supplied candidates. This measures "
            "follow-up experiment selection, not end-to-end equation discovery or candidate generation."
        ),
        "parameters": {
            "systems": n_systems, "replicates_per_system": replicates,
            "observations_before_follow_up": OBSERVATIONS, "follow_up_measurements": FOLLOW_UPS,
            "candidate_cloud": CLOUD_SIZE, "trust_radius_standardized": TRUST_RADIUS,
            "jitter_scale": JITTER_SCALE, "minimum_separation_standardized": MIN_SEPARATION,
            "families": ["cubic", "transcendental", "rational"],
        },
        "results": summaries,
        "decision": {
            "primary_1pct_pass": bool(primary["active_beats_random"] and primary["active_not_worse_than_baseline"]),
            "secondary_5pct_pass": bool(secondary["active_beats_random"] and secondary["active_not_worse_than_baseline"]),
            "interpretation": (
                "Evidence supports this selector on this synthetic conditional-identification task."
                if primary["active_beats_random"] and primary["active_not_worse_than_baseline"]
                else "The preregistered primary criterion was not met; do not adopt the selector."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--systems", type=int, default=SYSTEMS)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_benchmark(seed=args.seed, n_systems=args.systems, replicates=args.replicates)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result["decision"]["primary_1pct_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
