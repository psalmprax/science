#!/usr/bin/env python3
"""Frozen R29/R30 audit on new synthetic laws; no production promotion."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from apedp_dyn.calibration_challenge_audit import arm_state
from apedp_dyn.calibration_challenge_audit import audit_case as r30
from apedp_dyn.domain_aware_parameter_audit import audit_case as r29
from apedp_dyn.independent_equation_audit import exact_binomial_interval, load_config
from apedp_dyn.independent_parameter_audit import state

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "benchmarks/parameter_uncertainty_audit/R31_fresh_law_plan.json"


def run() -> dict:
    plan = json.loads(PLAN.read_bytes())
    cfg = load_config(ROOT)
    alpha29 = (1 - cfg.confidence) / (247 * 4 * 8)
    alpha30 = (1 - cfg.confidence) / (247 * 2 * 2 * 2)
    rows = []
    for i, family in enumerate(plan["families"]):
        truth, inputs, candidates = family
        for label, law in candidates.items():
            case = {"problem_key": f"{plan['seed_tag']}|{i}|{label}", "inputs": inputs,
                    "truth": truth, "law": law, "noise": plan["noise"],
                    "recorded_counted": "unlabeled"}
            # The frozen audit simulates source measurements; classification labels
            # are not supplied to either method. Fixture author knows the laws.
            a = r29(case, cfg, alpha29, alpha30)
            b = r30(case, cfg, alpha30)
            sa = state(a, "wide_variable_projection", "covariance")
            sb = arm_state(b, "disagreement")
            combined = ("REJECTED" if "REJECTED" in (sa, sb) else
                        "REFUSED" if "REFUSED" in (sa, sb) else "NOT_REJECTED")
            rows.append({"family": i, "label": label, "R29": sa, "R30": sb,
                         "R30_random": arm_state(b, "random"), "combined": combined,
                         "r29_receipt": a, "r30_receipt": b})
    counts = Counter((r["label"],r["combined"]) for r in rows)
    summary = [{"label": k, "status": v, "count": n} for (k,v),n in sorted(counts.items())]
    estimates = {}
    for group, labels in (("valid", {"truth", "same_shape"}), ("wrong", {"omitted", "near_alias"})):
        group_rows = [r for r in rows if r["label"] in labels]
        retained = sum(r["combined"] == "NOT_REJECTED" for r in group_rows)
        estimates[group] = {"retained": retained, "total": len(group_rows),
                            "exact_binomial_95pct": list(exact_binomial_interval(retained, len(group_rows), .05))}
    panels = [p for r in rows for p in r["r29_receipt"]["panels"] if p.get("testable")]
    panels += [p for r in rows for p in r["r30_receipt"]["panels"] if p["status"] == "TESTED"]
    return {"status": "AUDIT_ONLY_FRESH_SYNTHETIC_LAWS", "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
            "alpha29": alpha29, "alpha30": alpha30, "counts": summary, "estimates": estimates,
            "controls": {"panels": len(panels), "truth_rejected": sum(p["truth_control_rejected"] for p in panels), "offset_rejected": sum(p["offset_control_rejected"] for p in panels)}, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "rows"}, indent=2))
