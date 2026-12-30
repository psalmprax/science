#!/usr/bin/env python
"""Development replay, no promotion: matched H4/H6 versus two-check variants.

Every completed row of the disclosed December 5 curriculum and trap panels;
exact same first-reading and S5 plain rivals, same per-row noise streams.
A separate draw is only noise robustness on known structures, not a blind test.
No fixed source benchmark is modified. Output raw row outcomes and tallies.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
from typing import Any

import eval_contrast_beyond as evaluator

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.contrast_beyond_multi_confirm import (
    EXTENDED_BUDGET,
    hybrid_multi_confirm,
)

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = (
    ("H4", cb.hybrid, cb.HYBRID_MEASUREMENTS),
    ("H6", cb.hybrid, EXTENDED_BUDGET),
    ("MC4", hybrid_multi_confirm, cb.HYBRID_MEASUREMENTS),
    ("MC6", hybrid_multi_confirm, EXTENDED_BUDGET),
)


def evaluate(payload: tuple[dict[str, Any], list[dict[str, Any]], str]) -> dict[str, Any]:
    row, rivals, draw = payload
    problem = evaluator.problems()[row["problem_key"]]
    table = evaluator.the_table(problem, draw)
    incumbent = evaluator.analysis.in_force(row)
    candidates = [
        c
        for c in row["readings"][0].get("candidates", []) + rivals
        if c.get("law") and c.get("table_error") is not None
    ]
    result = {"problem_key": row["problem_key"], "reference": incumbent, "variants": {}}
    for tag, fn, budget in VARIANTS:
        try:
            out = fn(
                candidates,
                table["names"],
                table["X"],
                table["y"],
                table["ranges"],
                evaluator.source(problem, table, draw),
                incumbent=incumbent,
                measurements=budget,
                seed=table["seed"],
            )
            report = None if out.report is None else dict(out.report)
            if report is not None and "counted" not in report:
                report["counted"] = evaluator.recounted(report["law"], problem)
            result["variants"][tag] = {"report": report, **out.as_dict()}
        except Exception as exc:
            result["variants"][tag] = {
                "report": None,
                "verdict": "execution error",
                "asked": [],
                "error": f"{type(exc).__name__}: {exc}",
            }
    return result


def tally(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ref = [r["reference"] for r in rows]
    out = {"in_force": evaluator.tally(ref, ref)}
    for name, _, _ in VARIANTS:
        reports = [r["variants"][name]["report"] for r in rows]
        asked = [r["variants"][name]["asked"] for r in rows]
        v = evaluator.tally(reports, ref, asked)
        v["errors"] = sum("error" in r["variants"][name] for r in rows)
        out[name] = v
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--draw", default=evaluator.FIRST_DRAW)
    a = p.parse_args()
    sources = [
        ROOT / "benchmarks/wrong_reports/round3.json",
        ROOT / "benchmarks/wrong_reports/traps3.json",
    ]
    extra_path = ROOT / "benchmarks/search_recall/s8_run3.json"
    extra = json.loads(extra_path.read_text())
    candidate_map = {
        r["problem_key"]: [
            c
            for c in r.get("arms", {}).get("with views", {}).get("candidates", [])
            if c.get("view", "plain") == "plain"
        ]
        for r in extra["rows"]
    }
    evaluator.problems()  # fork workers inherit deterministic problem registry, not outcomes
    result = {
        "development_not_a_result": True,
        "scope": "all completed disclosed rows; same S5 plain candidates; no default change",
        "draw": a.draw,
        "sources": {
            str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
            for x in sources + [extra_path]
        },
        "sets": {},
    }
    for source in sources:
        rows = json.loads(source.read_text())["rows"]
        clean = [r for r in rows if not any("error" in q for q in r["readings"])]
        payloads = [(r, candidate_map.get(r["problem_key"], []), a.draw) for r in clean]
        raw = []
        if a.jobs > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.jobs) as pool:
                for i, row in enumerate(pool.map(evaluate, payloads, chunksize=2)):
                    raw.append(row)
                    if (i + 1) % 25 == 0:
                        print(source.stem, i + 1, len(clean), flush=True)
        else:
            for i, payload in enumerate(payloads):
                raw.append(evaluate(payload))
                if (i + 1) % 25 == 0:
                    print(source.stem, i + 1, len(clean), flush=True)
        result["sets"][source.stem] = {
            "completed": len(clean),
            "excluded_errors": len(rows) - len(clean),
            "tally": tally(raw),
            "rows": raw,
        }
        a.out.write_text(json.dumps(result, indent=2, allow_nan=False))
        print(source.stem, result["sets"][source.stem]["tally"], flush=True)
    result["pooled"] = tally([r for s in result["sets"].values() for r in s["rows"]])
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print("pooled", result["pooled"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
