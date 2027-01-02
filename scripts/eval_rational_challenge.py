#!/usr/bin/env python
"""Frozen independent sparse-rational candidate diagnostic, original max4 gate."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
from typing import Any

import eval_contrast_beyond as evaluator
from eval_ridge_challenge import polynomial_candidates

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.ridge_geometry import ridge_geometry_candidates
from apedp_dyn.discovery_l2.shape_candidates import projected_candidates
from apedp_dyn.discovery_l2.soft_disagreement import hybrid_soft
from apedp_dyn.discovery_l2.sparse_rational_candidates import sparse_rational_candidates
from apedp_dyn.recursion import curriculum

DRAW="independent-sparse-rational-v1"


def evaluate(row: dict[str,Any]) -> dict[str,Any]:
    problem=curriculum.Problem(row["key"],row["truth"],2,-1,.01)
    table=evaluator.the_table(problem,DRAW)
    X,y=table["X"],table["y"]
    base=polynomial_candidates(X,y)
    projected=projected_candidates(X,y)
    ridge=ridge_geometry_candidates(X,y)
    rational=sparse_rational_candidates(X,y)
    incumbent=min(base,key=lambda c:c["table_error"])
    pools={"H4":base,"R5":base+projected,"R6":base+projected+ridge,"R8":base+projected+rational}
    results={}
    for name,candidates in pools.items():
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
            raise RuntimeError("measurement cap exceeded")
        results[name]=result
    kinds={name:[evaluator.recounted(c["law"],problem) for c in pool] for name,pool in pools.items()}
    return {"key":row["key"],"family":row["family"],"stratum":row["stratum"],
            "truth_sha256":hashlib.sha256(row["truth"].encode()).hexdigest(),
            "H4":results["H4"],"R5":results["R5"],"R6":results["R6"],"R8":results["R8"],
            "rational":rational,"pool_kinds":kinds}


def summary(rows: list[dict[str,Any]]) -> dict[str,Any]:
    tags=("H4","R5","R6","R8")
    result={}
    for reference in tags[:-1]:
        ref=[r[reference]["report"] for r in rows]
        result[reference]={tag:evaluator.tally([r[tag]["report"] for r in rows],ref,[r[tag]["asked"] for r in rows])
                           for tag in tags}
    result["initial_pool_exact_recall"]={tag:sum("the law" in r["pool_kinds"][tag] for r in rows) for tag in tags}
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
    if len(rows)<80 or len(rows)!=len({r["key"] for r in rows}):
        raise ValueError("expected at least 80 unique rows")
    groups={}
    for row in rows:
        if not all(isinstance(row[k],str) and row[k] for k in ("key","truth","family","stratum")):
            raise ValueError("malformed challenge row")
        groups.setdefault(row["stratum"],[]).append(row)
    if len(groups)<2 or any(len(group)<40 for group in groups.values()):
        raise ValueError("at least 40 rows per stratum required")
    result={"scope":"separate experimental sparse rational geometry, independently supplied synthetic cases",
            "panel_sha256":hashlib.sha256(raw).hexdigest(),"draw":DRAW,"rows":[]}
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i,row in enumerate(pool.map(evaluate,rows,chunksize=1)):
            result["rows"].append(row)
            if (i+1)%10==0:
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
