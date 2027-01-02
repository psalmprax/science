#!/usr/bin/env python
"""Fixed candidate evaluation for an independently supplied two-input panel.

Input is a JSON object with schema 'apedp.two-input-challenge/v1', a seed
identifier and unique rows {key, truth, family, stratum}. Every problem uses
the original 1% synthetic noise, [1,5] table and existing wider scoring.
No truth or probe observation is delivered to any candidate proposer.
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

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.ridge_geometry import ridge_geometry_candidates
from apedp_dyn.discovery_l2.shape_candidates import projected_candidates
from apedp_dyn.discovery_l2.soft_disagreement import hybrid_soft
from apedp_dyn.recursion import curriculum

DRAW="independent-ridge-frozen-v1"


def polynomial_candidates(X: np.ndarray,y: np.ndarray) -> list[dict[str,Any]]:
    out=[]
    x,z=sp.symbols("x0 x1")
    scale=float(np.sqrt(np.mean(y*y)))
    for degree in range(1,5):
        powers=[(i,j) for i in range(degree+1) for j in range(degree+1-i)]
        A=np.column_stack([X[:,0]**i*X[:,1]**j for i,j in powers])
        coefs=np.linalg.lstsq(A,y,rcond=None)[0]
        expr=sum(float(c)*x**i*z**j for c,(i,j) in zip(coefs,powers,strict=True))
        err=float(np.sqrt(np.mean((A@coefs-y)**2))/scale)
        out.append({"law":str(expr),"table_error":err,"size":int(sp.count_ops(expr))+len(expr.atoms(sp.Float))})
    return out


def evaluate(row: dict[str,Any]) -> dict[str,Any]:
    # The runner holds truth, not the candidate proposers.
    problem=curriculum.Problem(row["key"],row["truth"],2,-1,.01)
    table=evaluator.the_table(problem,DRAW)
    X,y=table["X"],table["y"]
    base=polynomial_candidates(X,y)
    projected=projected_candidates(X,y)
    ridge=ridge_geometry_candidates(X,y)
    incumbent=min(base,key=lambda c:c["table_error"])
    results={}
    for name,candidates in (("H4",base),("R5",base+projected),("R6",base+projected+ridge)):
        measure=evaluator.source(problem,table,DRAW)
        if name=="H4":
            out=cb.hybrid(candidates,table["names"],X,y,table["ranges"],measure,incumbent=incumbent,
                          measurements=4,seed=table["seed"])
        else:
            out=hybrid_soft(candidates,table["names"],X,y,table["ranges"],measure,incumbent=incumbent,
                            measurements=4,seed=table["seed"],finite_first=True)
        report=None if out.report is None else dict(out.report)
        if report is not None and "counted" not in report:
            report["counted"]=evaluator.recounted(report["law"],problem)
        result={"report":report,**out.as_dict()}
        if len(result["asked"])>4 or len({tuple(a["row"]) for a in result["asked"]})!=len(result["asked"]):
            raise RuntimeError("measurement budget or uniqueness violated")
        results[name]=result
    return {"key":row["key"],"family":row["family"],"stratum":row["stratum"],
            "truth_sha256":hashlib.sha256(row["truth"].encode()).hexdigest(),
            "H4":results["H4"],"R5":results["R5"],"R6":results["R6"],"projected":projected,"ridge":ridge}


def summary(rows: list[dict[str,Any]]) -> dict[str,Any]:
    result={}
    for reference in ("H4","R5"):
        ref=[r[reference]["report"] for r in rows]
        result[reference]={tag:evaluator.tally([r[tag]["report"] for r in rows],ref,[r[tag]["asked"] for r in rows])
                           for tag in ("H4","R5","R6")}
    return result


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
    if len(rows)<120 or len(rows)!=len({r["key"] for r in rows}):
        raise ValueError("expected at least 120 unique rows")
    if len({r["stratum"] for r in rows})<2 or any(not all(isinstance(r[k],str) and r[k] for k in ("key","truth","family","stratum")) for r in rows):
        raise ValueError("malformed challenge rows")
    groups={}
    for r in rows:
        groups.setdefault(r["stratum"],[]).append(r)
    if any(len(group)<60 for group in groups.values()):
        raise ValueError("at least 60 rows per stratum required")
    result={"scope":"independently supplied finite synthetic panel, not product PySR or physical observations",
            "panel_sha256":hashlib.sha256(raw).hexdigest(),"draw":DRAW,"rows":[]}
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i,row in enumerate(pool.map(evaluate,rows,chunksize=1)):
            result["rows"].append(row)
            if (i+1)%20==0:
                print(i+1,len(rows),flush=True)
    result["summary"]={"all":summary(result["rows"])}
    for stratum in groups:
        result["summary"][stratum]=summary([r for r in result["rows"] if r["stratum"]==stratum])
    result["families"]={family:summary([r for r in result["rows"] if r["family"]==family])
                        for family in sorted({r["family"] for r in rows})}
    a.out.write_text(json.dumps(result,sort_keys=True,allow_nan=False))
    print(json.dumps(result["summary"],indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
