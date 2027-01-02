#!/usr/bin/env python
"""Separate diagnostic budget curve, never a new production max-four benchmark.

R5/R6 candidate pools are held fixed across budgets 4/8/12. The labelled
oracle supplies the known truth expression and makes it incumbent: deliberate
truth leakage to diagnose missing-form recall/prioritization, not discovery.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
from typing import Any

import eval_contrast_beyond as evaluator
import numpy as np
import sympy as sp
from eval_ridge_challenge import polynomial_candidates

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.ridge_geometry import ridge_geometry_candidates
from apedp_dyn.discovery_l2.shape_candidates import projected_candidates
from apedp_dyn.discovery_l2.soft_disagreement import hybrid_soft
from apedp_dyn.recursion import curriculum

DRAW="independent-query-budget-v1"
BUDGETS=(4,8,12)


def evaluate(row: dict[str,Any]) -> dict[str,Any]:
    problem=curriculum.Problem(row["key"],row["truth"],2,-1,.01)
    table=evaluator.the_table(problem,DRAW)
    X,y=table["X"],table["y"]
    base=polynomial_candidates(X,y)
    projected=projected_candidates(X,y)
    ridge=ridge_geometry_candidates(X,y)
    incumbent=min(base,key=lambda c:c["table_error"])
    # The known-law oracle is deliberately privileged and clearly labelled;
    # all other arms see only training rows and their own queried readings.
    expr=sp.sympify(row["truth"])
    pred=np.asarray(table["law"](*X.T),dtype=float)*np.ones(len(X))
    scale=float(np.sqrt(np.mean(y*y)))
    truth={"law":str(expr),"size":int(sp.count_ops(expr))+len(expr.atoms(sp.Float)),
           "table_error":float(np.sqrt(np.mean((pred-y)**2))/scale),"origin":"oracle_truth_leak"}
    pools={"R5":base+projected,"R6":base+projected+ridge}
    results={}
    for name,candidates in (*pools.items(),("oracle",pools["R6"]+[truth])):
        for budget in BUDGETS:
            out=hybrid_soft(candidates,table["names"],X,y,table["ranges"],evaluator.source(problem,table,DRAW),
                            incumbent=truth if name=="oracle" else incumbent,measurements=budget,
                            seed=table["seed"],finite_first=True)
            report=None if out.report is None else dict(out.report)
            if report is not None and "counted" not in report:
                report["counted"]=evaluator.recounted(report["law"],problem)
            result={"report":report,**out.as_dict()}
            if len(result["asked"])>budget or len({tuple(a["row"]) for a in result["asked"]})!=len(result["asked"]):
                raise RuntimeError("budget or unique reading invariant violated")
            results[f"{name}_{budget}"]=result
    baseline=cb.hybrid(base,table["names"],X,y,table["ranges"],evaluator.source(problem,table,DRAW),
                       incumbent=incumbent,measurements=4,seed=table["seed"])
    report=None if baseline.report is None else dict(baseline.report)
    if report is not None and "counted" not in report:
        report["counted"]=evaluator.recounted(report["law"],problem)
    results["H4_4"]={"report":report,**baseline.as_dict()}
    if len(results["H4_4"]["asked"])>4 or len({tuple(a["row"]) for a in results["H4_4"]["asked"]})!=len(results["H4_4"]["asked"]):
        raise RuntimeError("baseline budget or uniqueness invariant violated")
    # Scoring candidate-pool recall is performed only after all selection runs;
    # no precomputed truth labels are supplied to any candidate/gate.
    kinds={name:[evaluator.recounted(c["law"],problem) for c in pool] for name,pool in pools.items()}
    return {"key":row["key"],"family":row["family"],"stratum":row["stratum"],
            "truth_sha256":hashlib.sha256(row["truth"].encode()).hexdigest(),
            "results":results,"pool_kinds":kinds}


def summary(rows: list[dict[str,Any]]) -> dict[str,Any]:
    tags=("H4_4",*(f"{name}_{budget}" for name in ("R5","R6","oracle") for budget in BUDGETS))
    curves={}
    for baseline in ("H4_4","R5_4","R6_4"):
        ref=[r["results"][baseline]["report"] for r in rows]
        curves[baseline]={tag:evaluator.tally([r["results"][tag]["report"] for r in rows],ref,[r["results"][tag]["asked"] for r in rows]) for tag in tags}
    recall={name:sum("the law" in r["pool_kinds"][name] for r in rows) for name in ("R5","R6")}
    return {"curves":curves,"initial_pool_exact_recall":recall}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=3)
    a=p.parse_args()
    raw=a.panel.read_bytes()
    panel=json.loads(raw)
    if panel["schema"]!="apedp.two-input-challenge/v1" or not isinstance(panel["seed"],str):
        raise ValueError("unexpected challenge schema")
    rows=panel["rows"]
    if len(rows)<80 or len(rows)!=len({r["key"] for r in rows}):
        raise ValueError("expected at least 80 unique rows")
    groups={}
    for row in rows:
        if not all(isinstance(row[k],str) and row[k] for k in ("key","truth","family","stratum")):
            raise ValueError("malformed challenge row")
        groups.setdefault(row["stratum"],[]).append(row)
    if len(groups)<2 or any(len(group)<40 for group in groups.values()):
        raise ValueError("at least 40 rows per stratum required")
    result={"scope":"separate synthetic budget diagnostic, oracle truth leak, not promotion",
            "panel_sha256":hashlib.sha256(raw).hexdigest(),"draw":DRAW,"budgets":BUDGETS,"rows":[]}
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i,row in enumerate(pool.map(evaluate,rows,chunksize=1)):
            result["rows"].append(row)
            if (i+1)%10==0:
                print(i+1,len(rows),flush=True)
    result["summary"]={"all":summary(result["rows"])}
    for stratum in groups:
        result["summary"][stratum]=summary([r for r in result["rows"] if r["stratum"]==stratum])
    a.out.write_text(json.dumps(result,sort_keys=True,allow_nan=False))
    print(json.dumps(result["summary"],indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
