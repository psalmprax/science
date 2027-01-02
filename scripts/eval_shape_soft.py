#!/usr/bin/env python
"""Development only: paired rank-only soft ambiguity probe, same candidate set."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from typing import Any

import eval_contrast_beyond as evaluator

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.soft_disagreement import hybrid_soft

ROOT=Path(__file__).resolve().parents[1]


def run(payload: tuple[dict[str,Any],list[dict[str,Any]],dict[str,Any],bool,bool]) -> dict[str,Any]:
    row,rivals,old,finite_first,projected_only=payload
    problem=evaluator.problems()[row["problem_key"]]
    table=evaluator.the_table(problem,evaluator.FIRST_DRAW)
    incumbent=evaluator.analysis.in_force(row)
    candidates=[c for c in row["readings"][0].get("candidates",[])+rivals if c.get("law") and c.get("table_error") is not None]+([] if projected_only and problem.inputs==1 else old["added"])
    out=hybrid_soft(candidates,table["names"],table["X"],table["y"],table["ranges"],
                    evaluator.source(problem,table,evaluator.FIRST_DRAW),incumbent=incumbent,
                    measurements=cb.HYBRID_MEASUREMENTS,seed=table["seed"],finite_first=finite_first)
    report=None if out.report is None else dict(out.report)
    if report is not None and "counted" not in report:
        report["counted"]=evaluator.recounted(report["law"],problem)
    return {"key":problem.key,"reference":incumbent,"H4":old["H4"],"shape":old["challenger"],"soft":{"report":report,**out.as_dict()}}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--r1",type=Path,required=True)
    p.add_argument("--r2",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--group",choices=("round3","traps3"),default="traps3")
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--finite-first",action="store_true")
    p.add_argument("--projected-only",action="store_true")
    a=p.parse_args()
    prior=[json.loads(path.read_text())["sets"][a.group]["rows"] for path in (a.r1,a.r2)]
    old={q["key"]:q for q in prior[0]+prior[1]}
    extras={q["problem_key"]:[c for c in q.get("arms",{}).get("with views",{}).get("candidates",[]) if c.get("view","plain")=="plain"] for q in json.loads((ROOT/"benchmarks/search_recall/s8_run3.json").read_text())["rows"]}
    source=json.loads((ROOT/f"benchmarks/wrong_reports/{a.group}.json").read_text())["rows"]
    eligible=[r for r in source if not any("error" in q for q in r["readings"])]
    if {r["problem_key"] for r in eligible}!=set(old):
        raise ValueError("incomplete or duplicated paired input coverage")
    work=[(r,extras.get(r["problem_key"],[]),old[r["problem_key"]],a.finite_first,a.projected_only) for r in eligible]
    evaluator.problems()
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.jobs) as pool:
        rows=list(pool.map(run,work,chunksize=1))
    ref=[r["reference"] for r in rows]
    tally={tag:evaluator.tally([r[tag]["report"] for r in rows],ref,[r[tag].get("asked",[]) for r in rows]) for tag in ("H4","shape","soft")}
    a.out.write_text(json.dumps({"status":"development_only","group":a.group,"finite_first":a.finite_first,"projected_only":a.projected_only,"summary":tally,"rows":rows},sort_keys=True,allow_nan=False))
    print(tally,flush=True)


if __name__=="__main__":
    main()
