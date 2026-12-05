#!/usr/bin/env python3
"""Post-hoc diagnostic of QED-002 MMLM V2 on the already inspected system family.

This is deliberately NOT confirmatory: it reuses the QED-002 systems and seeds.
It checks whether one-for-one exchange and QAOA shortlist ordering repair the
V1 failure mode before a fresh-seed protocol is designed.
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apedp_dyn.qed.arms import ARMS, run_arm  # noqa: E402
from apedp_dyn.qed.records import oracle_sweep  # noqa: E402
from apedp_dyn.qed.referee import VALID, adjudicate  # noqa: E402
from apedp_mmlm.quantum_discovery import MMLMQEDProposer, MMLMQEDProposerV2  # noqa: E402
from scripts.benchmark_qed_002_mmlm import FAMILIES, build_task  # noqa: E402

SEARCH_SEEDS = (101, 202)
BUDGET = 64
BOOTSTRAP_SAMPLES = 200
V1 = "mmlm_hubo_qaoa_v1"
V2 = "mmlm_hubo_qaoa_v2"
ARMS_TO_RUN = (*tuple(ARMS), V1, V2)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _run_arm(name: str, task: Any, seed: int):
    if name == V1:
        return MMLMQEDProposer(pair_exchange=False).run_task(task, seed=seed)
    if name == V2:
        return MMLMQEDProposerV2().run_task(task, seed=seed)
    return run_arm(name, task, seed=seed)


def _evaluate(name: str, task: Any, seed: int) -> dict[str, Any]:
    result = _run_arm(name, task, seed)
    if result.evaluations > task.budget:
        raise AssertionError(f"{name} exceeded {task.budget} objective fits")
    decision = adjudicate(
        task,
        result,
        seed=task.seed * 1_000_003 + seed,
        bootstrap_samples=BOOTSTRAP_SAMPLES,
        stability_replicates=16,
    ).as_dict()
    detail = dict(result.detail)
    return {
        "arm": name,
        "task_id": task.name,
        "family": task.name.split("/")[1],
        "data_seed": task.seed,
        "search_seed": int(seed),
        "status": decision["status"],
        "recovered": bool(decision["recovered"]),
        "primary_success": decision["status"] == VALID and bool(decision["recovered"]),
        "five_check_certificate": bool(decision["checks"])
        and all(bool(check["passed"]) for check in decision["checks"]),
        "support": list(decision["support"]),
        "coefficients": list(decision["coefficients"]),
        "holdout_r2": decision["holdout_r2"],
        "objective_fits": int(result.evaluations),
        "budget": int(result.budget),
        "wall_seconds": float(result.seconds),
        "search_detail": detail,
        "adjudication": decision,
    }


def _summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    selected = [row for row in rows if row["arm"] == arm]
    statuses: dict[str, int] = defaultdict(int)
    for row in selected:
        statuses[row["status"]] += 1
    count = len(selected)
    return {
        "evaluated_blocks": count,
        "primary_successes": sum(bool(row["primary_success"]) for row in selected),
        "exact_support_recoveries": sum(bool(row["recovered"]) for row in selected),
        "full_five_check_certificates": sum(bool(row["five_check_certificate"]) for row in selected),
        "alternatives": statuses["ALTERNATIVE"],
        "invalid": statuses["INVALID"],
        "abstentions": statuses["ABSTAIN"],
        "mean_objective_fits": float(np.mean([row["objective_fits"] for row in selected]))
        if count else None,
        "mean_wall_seconds": float(np.mean([row["wall_seconds"] for row in selected]))
        if count else None,
    }


def run_diagnostic(
    *,
    search_seeds: tuple[int, ...] = SEARCH_SEEDS,
    budget: int = BUDGET,
) -> dict[str, Any]:
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    family_eligible: dict[str, int] = defaultdict(int)

    for family_index, family in enumerate(FAMILIES):
        for variant in range(3):
            data_seed = 20261205 + family_index * 100 + variant
            task = build_task(family, variant, data_seed=data_seed, budget=budget)
            oracle = oracle_sweep(task)
            eligible = bool(oracle.get("agrees_with_truth")) and float(
                oracle.get("margin", 0.0)
            ) > 0.0
            case = {
                "task_id": task.name,
                "family": family,
                "variant": variant,
                "data_seed": data_seed,
                "oracle_eligible": eligible,
                "oracle_margin": float(oracle.get("margin", 0.0)),
                "planted_support": list(task.truth_names),
                "rows": [],
            }
            if eligible:
                family_eligible[family] += 1
                for seed in search_seeds:
                    for arm in ARMS_TO_RUN:
                        row = _evaluate(arm, task, seed)
                        rows.append(row)
                        case["rows"].append(row)
            else:
                case["ineligibility_reason"] = (
                    "development-only exhaustive oracle did not uniquely select the planted support"
                )
            cases.append(case)

    summaries = {arm: _summary(rows, arm) for arm in ARMS_TO_RUN}
    per_family = {}
    for family in FAMILIES:
        family_rows = [row for row in rows if row["family"] == family]
        per_family[family] = {arm: _summary(family_rows, arm) for arm in ARMS_TO_RUN}

    by_system: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_system[row["task_id"]][row["arm"]].append(bool(row["primary_success"]))
    v2_vs_v1 = {
        "systems_v2_higher_rate": 0,
        "systems_v2_lower_rate": 0,
        "systems_equal_rate": 0,
        "mean_v2_minus_v1_system_rate": None,
    }
    deltas = []
    for outcomes in by_system.values():
        left, right = outcomes.get(V2, []), outcomes.get(V1, [])
        if not left or not right:
            continue
        delta = float(np.mean(right) - np.mean(left))
        deltas.append(delta)
        if delta > 0:
            v2_vs_v1["systems_v2_higher_rate"] += 1
        elif delta < 0:
            v2_vs_v1["systems_v2_lower_rate"] += 1
        else:
            v2_vs_v1["systems_equal_rate"] += 1
    if deltas:
        v2_vs_v1["mean_v2_minus_v1_system_rate"] = float(np.mean(deltas))

    v2 = [row for row in rows if row["arm"] == V2]
    qaoa_exclusive_available = [
        int(row["search_detail"].get("qaoa_exclusive_candidates_available", 0))
        for row in v2
    ]
    qaoa_exclusive_scored = [
        int(row["search_detail"].get("qaoa_exclusive_candidates_scored", 0))
        for row in v2
    ]
    eligible_count = sum(bool(case["oracle_eligible"]) for case in cases)

    return {
        "record": "qed_002_mmlm_v2_posthoc_diagnostic",
        "schema": "qed.mmlm.v2.diagnostic/1",
        "generated_on": date.today().isoformat(),
        "status": "POST_HOC_DIAGNOSTIC_NOT_CONFIRMATORY",
        "reason": (
            "Reuses QED-002 equations, coefficients, data-generation seeds, and search seeds; "
            "therefore it cannot be presented as a fresh blind replication."
        ),
        "scope": {
            "requested_systems": len(FAMILIES) * 3,
            "eligible_systems": eligible_count,
            "ineligible_systems": len(cases) - eligible_count,
            "eligible_per_family": dict(family_eligible),
            "all_requested_systems_identifiable": eligible_count == len(cases),
            "same_system_family_as_qed_002": True,
        },
        "arms": list(ARMS_TO_RUN),
        "budget_per_arm": budget,
        "search_seeds": list(search_seeds),
        "arm_summary": summaries,
        "family_summary": per_family,
        "v2_vs_v1_system_level_descriptive_comparison": v2_vs_v1,
        "v2_qaoa_attribution": {
            "runs": len(v2),
            "runs_with_qaoa_exclusive_candidates_available": sum(x > 0 for x in qaoa_exclusive_available),
            "runs_with_qaoa_exclusive_candidates_scored": sum(x > 0 for x in qaoa_exclusive_scored),
            "mean_qaoa_exclusive_candidates_available": (
                float(np.mean(qaoa_exclusive_available)) if qaoa_exclusive_available else 0.0
            ),
            "mean_qaoa_exclusive_candidates_scored": (
                float(np.mean(qaoa_exclusive_scored)) if qaoa_exclusive_scored else 0.0
            ),
        },
        "cases": cases,
        "evaluation_rows": rows,
        "runtime_seconds": float(time.perf_counter() - started),
        "limitations": [
            "This is a post-hoc reuse of QED-002 systems and seeds, not confirmatory evidence.",
            "The equation grammar contains all planted terms; no out-of-grammar mechanism discovery is tested.",
            "Equal objective-fit budgets do not equalise all computation; wall time and fit usage are reported separately.",
            "QAOA is statevector simulated on classical hardware; no quantum hardware or quantum speedup is measured.",
            "No superiority or significance claim is made from this diagnostic.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "qed_002_mmlm_v2_diagnostic.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEARCH_SEEDS))
    parser.add_argument("--budget", type=int, default=BUDGET)
    args = parser.parse_args(argv)
    record = run_diagnostic(search_seeds=tuple(args.seeds), budget=args.budget)
    record["command"] = (
        "python scripts/diagnose_qed_002_mmlm_v2.py "
        f"--seeds {' '.join(map(str, args.seeds))} --budget {args.budget}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_json_safe(record), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for arm, summary in record["arm_summary"].items():
        print(
            f"{arm:22s} primary={summary['primary_successes']}/"
            f"{summary['evaluated_blocks']} full_cert={summary['full_five_check_certificates']} "
            f"mean_wall_s={summary['mean_wall_seconds']}"
        )
    print("V2 vs V1 (descriptive only):", v2_vs_v1 if (v2_vs_v1 := record["v2_vs_v1_system_level_descriptive_comparison"]) else {})
    print("QAOA-exclusive attribution:", record["v2_qaoa_attribution"])
    print("Post-hoc diagnostic written:", args.output)
    return 0 if record["scope"]["all_requested_systems_identifiable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
