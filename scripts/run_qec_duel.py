#!/usr/bin/env python3
"""Run the APEDP vs Constructive Universe QEC discovery comparison.

Both engines see the same development profile and receive 128 exact
candidate-score evaluations. The independent evaluator reconstructs and
rescores only the selected candidates. Paired held-out profiles are never
shown to either search engine; they are used only after candidate selection.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CUE_SRC = ROOT / "constructive_qec" / "src"
TASK_PATH = ROOT / "benchmarks" / "qec_duel" / "task_v1.json"
EVALUATOR_PATH = ROOT / "benchmarks" / "qec_duel" / "evaluator.py"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CUE_SRC))

from apedp_dyn.vqc.qec_duel.arm import search as apedp_search  # noqa: E402, I001
from constructive_qec.search import search as universe_search  # noqa: E402, I001


def load_evaluator():
    spec = importlib.util.spec_from_file_location("qec_duel_independent_evaluator", EVALUATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load independent QEC evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_candidate


def make_profile(seed: int) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    p_x = [10.0 ** rng.uniform(-3.7, -1.7) for _ in range(15)]
    p_z = [10.0 ** rng.uniform(-4.2, -2.0) for _ in range(15)]
    return p_x, p_z


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _ratio_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("at least one paired ratio is required")
    return {
        "constructive_win_count": sum(value > 1.0 for value in values),
        "geometric_mean_apedp_over_constructive": geometric_mean(values),
        "median_apedp_over_constructive": statistics.median(values),
    }


def run_development(task: dict[str, Any]) -> dict[str, Any]:
    independent_score = load_evaluator()
    budget = int(task["search_contract"]["exact_candidate_evaluation_budget_per_engine"])
    apedp_seed = int(task["search_contract"]["apedp_random_seed"])
    beam_width = int(task["search_contract"]["constructive_universe_beam_width"])
    universe_seed = int(task["search_contract"]["constructive_universe_random_seed"])
    development_seeds = [int(value) for value in task["development_profile_seeds"]]
    heldout_seeds = [int(value) for value in task["heldout_profile_seeds"]]
    if not development_seeds or not heldout_seeds:
        raise ValueError("development and held-out profile lists must be non-empty")

    rows = []
    development_ratios = []
    for dev_seed in development_seeds:
        px_dev, pz_dev = make_profile(dev_seed)
        arm_a = apedp_search(px_dev, pz_dev, budget=budget, seed=apedp_seed)
        arm_b = universe_search(
            px_dev, pz_dev, budget=budget, beam_width=beam_width, seed=universe_seed
        )
        score_a_dev = independent_score(arm_a["candidate"], px_dev, pz_dev)
        score_b_dev = independent_score(arm_b["candidate"], px_dev, pz_dev)
        if arm_a["candidate_evaluations"] != budget:
            raise AssertionError("APEDP arm did not consume the declared exact-score budget")
        if arm_b["candidate_evaluations"] != budget:
            raise AssertionError("Constructive Universe arm did not consume the declared exact-score budget")

        dev_ratio = float(score_a_dev["logical_failure"]) / float(score_b_dev["logical_failure"])
        development_ratios.append(dev_ratio)
        rows.append({
            "development_seed": dev_seed,
            "budget_per_engine": budget,
            "search_wall_seconds": {
                "apedp": arm_a["search_wall_seconds"],
                "constructive_universe": arm_b["search_wall_seconds"],
            },
            "secondary_proposal_counts": {
                "apedp": arm_a["proposal_evaluations"],
                "constructive_universe_proxy": arm_b["proxy_evaluations"],
            "constructive_universe_random_restarts": arm_b["random_restart_proposals"],
            },
            "apedp": {
                "candidate": arm_a["candidate"],
                "development": score_a_dev,
            },
            "constructive_universe": {
                "candidate": arm_b["candidate"],
                "development": score_b_dev,
            },
            "ratio_apedp_over_constructive": {"development": dev_ratio},
        })

    # Cross-score every frozen development candidate against every held-out
    # profile. This prevents a candidate from receiving a single lucky paired
    # holdout and provides a 10 x 10 out-of-sample matrix by default.
    heldout_profiles = [
        (seed, *make_profile(seed)) for seed in heldout_seeds
    ]
    all_heldout_ratios: list[float] = []
    ratios_by_holdout_seed: dict[int, list[float]] = {seed: [] for seed in heldout_seeds}
    for row in rows:
        a_scores = []
        b_scores = []
        ratios = []
        for holdout_seed, px_holdout, pz_holdout in heldout_profiles:
            score_a = independent_score(row["apedp"]["candidate"], px_holdout, pz_holdout)
            score_b = independent_score(
                row["constructive_universe"]["candidate"], px_holdout, pz_holdout
            )
            ratio = float(score_a["logical_failure"]) / float(score_b["logical_failure"])
            a_scores.append({"seed": holdout_seed, **score_a})
            b_scores.append({"seed": holdout_seed, **score_b})
            ratios.append(ratio)
            all_heldout_ratios.append(ratio)
            ratios_by_holdout_seed[holdout_seed].append(ratio)
        row["apedp"]["heldout_all_profiles"] = a_scores
        row["constructive_universe"]["heldout_all_profiles"] = b_scores
        row["ratio_apedp_over_constructive"]["heldout_geometric_mean"] = geometric_mean(ratios)
        row["ratio_apedp_over_constructive"]["heldout_median"] = statistics.median(ratios)
        row["ratio_apedp_over_constructive"]["heldout_constructive_wins"] = sum(
            value > 1.0 for value in ratios
        )

    profile_level_ratios = [
        geometric_mean(ratios_by_holdout_seed[seed]) for seed in heldout_seeds
    ]
    candidate_level_ratios = [
        float(row["ratio_apedp_over_constructive"]["heldout_geometric_mean"])
        for row in rows
    ]
    heldout_profile_results = [
        {
            "seed": seed,
            "geometric_mean_apedp_over_constructive": geometric_mean(ratios_by_holdout_seed[seed]),
            "constructive_wins_across_development_candidates": sum(
                value > 1.0 for value in ratios_by_holdout_seed[seed]
            ),
        }
        for seed in heldout_seeds
    ]

    return {
        "task_id": task["task_id"],
        "protocol_status": task["status"],
        "candidate_evaluation_budget": budget,
        "constructive_universe_seed": universe_seed,
        "resource_accounting": (
            "equal exact ML score-evaluation count; surrogate-proxy calls and wall time "
            "are separately reported, so this is not equal-total-compute accounting"
        ),
        "profile_count": len(rows),
        "development": _ratio_summary(development_ratios),
        "heldout": {
            **_ratio_summary(all_heldout_ratios),
            "candidate_count": len(rows),
            "heldout_profile_count": len(heldout_profiles),
            "candidate_by_profile_evaluations": len(rows) * len(heldout_profiles),
            "profile_level_summary": _ratio_summary(profile_level_ratios),
            "candidate_level_summary": _ratio_summary(candidate_level_ratios),
            "profile_results": heldout_profile_results,
            "statistical_unit": "held-out noise profile; candidate-by-profile cells are correlated and must not be treated as independent samples",
            "search_exposure": "none; every frozen development candidate is only rescored",
            "aggregation": "paired cross-product of all development-selected candidates and all held-out profiles",
        },
        "scope": {
            "claim": "proposer-method comparison within a fixed 15-qubit CSS repetition-product family",
            "not_claimed": [
                "full-system comparison of APEDP against the independent engine",
                "new abstract code family",
                "fault-tolerant circuit",
                "noisy syndrome extraction",
                "threshold",
                "hardware advantage",
                "global superiority of either discovery architecture",
            ],
        },
        "profiles": rows,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("development",), default="development")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "qec_duel" / "results_development.json",
    )
    args = parser.parse_args()
    task = json.loads(TASK_PATH.read_text(encoding="utf-8"))
    report = run_development(task)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "profiles"}, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
