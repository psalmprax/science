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

from apedp_dyn.vqc.qec_duel.arm import search as apedp_search
from constructive_qec.search import search as universe_search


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


def run_development(task: dict[str, Any]) -> dict[str, Any]:
    independent_score = load_evaluator()
    budget = int(task["search_contract"]["exact_candidate_evaluation_budget_per_engine"])
    apedp_seed = int(task["search_contract"]["apedp_random_seed"])
    beam_width = int(task["search_contract"]["constructive_universe_beam_width"])
    development_seeds = [int(value) for value in task["development_profile_seeds"]]
    heldout_seeds = [int(value) for value in task["heldout_profile_seeds"]]
    if len(development_seeds) != len(heldout_seeds):
        raise ValueError("development and held-out profile lists must be paired")

    rows = []
    development_ratios = []
    heldout_ratios = []
    for index, dev_seed in enumerate(development_seeds):
        px_dev, pz_dev = make_profile(dev_seed)
        arm_a = apedp_search(px_dev, pz_dev, budget=budget, seed=apedp_seed)
        arm_b = universe_search(
            px_dev, pz_dev, budget=budget, beam_width=beam_width
        )
        score_a_dev = independent_score(
            arm_a["candidate"], px_dev, pz_dev
        )
        score_b_dev = independent_score(
            arm_b["candidate"], px_dev, pz_dev
        )
        if arm_a["candidate_evaluations"] != budget:
            raise AssertionError("APEDP arm did not consume the declared exact-score budget")
        if arm_b["candidate_evaluations"] != budget:
            raise AssertionError("Constructive Universe arm did not consume the declared exact-score budget")

        holdout_seed = heldout_seeds[index]
        px_holdout, pz_holdout = make_profile(holdout_seed)
        score_a_holdout = independent_score(
            arm_a["candidate"], px_holdout, pz_holdout
        )
        score_b_holdout = independent_score(
            arm_b["candidate"], px_holdout, pz_holdout
        )

        dev_ratio = float(score_a_dev["logical_failure"]) / float(score_b_dev["logical_failure"])
        heldout_ratio = float(score_a_holdout["logical_failure"]) / float(score_b_holdout["logical_failure"])
        development_ratios.append(dev_ratio)
        heldout_ratios.append(heldout_ratio)
        rows.append({
            "development_seed": dev_seed,
            "heldout_seed": holdout_seed,
            "budget_per_engine": budget,
            "search_wall_seconds": {
                "apedp": arm_a["search_wall_seconds"],
                "constructive_universe": arm_b["search_wall_seconds"],
            },
            "secondary_proposal_counts": {
                "apedp": arm_a["proposal_evaluations"],
                "constructive_universe_proxy": arm_b["proxy_evaluations"],
            },
            "apedp": {
                "candidate": arm_a["candidate"],
                "development": score_a_dev,
                "heldout": score_a_holdout,
            },
            "constructive_universe": {
                "candidate": arm_b["candidate"],
                "development": score_b_dev,
                "heldout": score_b_holdout,
            },
            "ratio_apedp_over_constructive": {
                "development": dev_ratio,
                "heldout": heldout_ratio,
            },
        })

    return {
        "task_id": task["task_id"],
        "protocol_status": task["status"],
        "candidate_evaluation_budget": budget,
        "resource_accounting": "equal exact ML score-evaluation count; surrogate-proxy calls and wall time are separately reported",
        "profile_count": len(rows),
        "development": {
            "constructive_win_count": sum(value > 1.0 for value in development_ratios),
            "geometric_mean_apedp_over_constructive": geometric_mean(development_ratios),
            "median_apedp_over_constructive": statistics.median(development_ratios),
        },
        "heldout": {
            "constructive_win_count": sum(value > 1.0 for value in heldout_ratios),
            "geometric_mean_apedp_over_constructive": geometric_mean(heldout_ratios),
            "median_apedp_over_constructive": statistics.median(heldout_ratios),
            "search_exposure": "none; only frozen development candidates are rescored",
        },
        "scope": {
            "claim": "code-capacity, site-assignment comparison only",
            "not_claimed": [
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
