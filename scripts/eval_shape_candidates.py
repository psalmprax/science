#!/usr/bin/env python
"""Development only: historical paired H4 and builder-generated fresh controls."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import eval_contrast_beyond as evaluator
import numpy as np
import sympy as sp

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.shape_candidates import projected_candidates, shape_candidates
from apedp_dyn.discovery_l2.soft_disagreement import hybrid_soft
from apedp_dyn.recursion import curriculum

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/evidence/checkpoints/APEDP-R18-flagship-development-evidence.zip"
RIVALS = ROOT / "benchmarks/search_recall/s8_run3.json"
ARCHIVE_SHA = "3f79a1f585444e0954ab21ac69dcf154b0d829dc69f550101e8143d19a13db1f"


def outcome(problem: curriculum.Problem, table: dict[str, Any], candidates: list[dict[str,Any]], incumbent: dict[str,Any] | None, draw: str, finite_first: bool = False) -> dict[str,Any]:
    selector = hybrid_soft if finite_first else cb.hybrid
    extra = {"finite_first": True} if finite_first else {}
    out = selector(candidates,table["names"],table["X"],table["y"],table["ranges"],
                    evaluator.source(problem,table,draw),incumbent=incumbent,
                    measurements=cb.HYBRID_MEASUREMENTS,seed=table["seed"],**extra)
    report = None if out.report is None else dict(out.report)
    if report is not None and "counted" not in report:
        report["counted"]=evaluator.recounted(report["law"],problem)
    return {"report":report,**out.as_dict()}


def historical(payload: tuple[dict[str,Any],list[dict[str,Any]],dict[str,Any],str]) -> dict[str,Any]:
    row,rivals,old,draw=payload
    problem=evaluator.problems()[row["problem_key"]]
    table=evaluator.the_table(problem,draw)
    incumbent=evaluator.analysis.in_force(row)
    candidates=[c for c in row["readings"][0].get("candidates",[])+rivals if c.get("law") and c.get("table_error") is not None]
    new=projected_candidates(table["X"],table["y"]) if problem.inputs==2 else shape_candidates(table["X"],table["y"],"x0")
    result=outcome(problem,table,candidates+new,incumbent,draw)
    return {"key":problem.key,"reference":incumbent,"H4":old,"challenger":result,"added":new}


def polynomial_candidates(X: np.ndarray,y: np.ndarray) -> list[dict[str,Any]]:
    out=[]
    x=X[:,0]
    scale=float(np.sqrt(np.mean(y*y)))
    symbol=sp.Symbol("x0")
    for d in range(1,5):
        coefficients=np.polynomial.polynomial.polyfit(x,y,d)
        expr=sum(float(c)*symbol**i for i,c in enumerate(coefficients))
        error=float(np.sqrt(np.mean((np.polynomial.polynomial.polyval(x,coefficients)-y)**2))/scale)
        out.append({"law":str(expr),"table_error":error,"size":int(sp.count_ops(expr))+len(expr.atoms(sp.Float))})
    return out


def fresh(index: int, finite_first: bool = False, new_candidates: list[dict[str,Any]] | None = None) -> dict[str,Any]:
    # Separate generator with four in-library and four deliberately absent
    # structures, new coefficients and keys; all candidate fitting excludes truth.
    rng=np.random.default_rng(873621+index)
    a=float(rng.uniform(.8,2.4))
    p=float(rng.uniform(.1,.8))
    q=float(rng.uniform(1,3))
    forms=(f"{a}*tanh((x0-{q})/{p})", f"{a}*log(x0+{p})", f"{a}/(x0+{p})", f"{a}*exp(-x0/{q})",
           f"{a}*atan(x0-{q})", f"{a}*exp(-((x0-{q})/{p})**2)", f"{a}*x0**2+{p}*x0", f"{a}*sin(x0)*cos({p}*x0)")
    family=index%len(forms)
    problem=curriculum.Problem(f"R28-shape-fresh|{index}",forms[family],1,-1,.01)
    draw="R28-shape-fresh"
    table=evaluator.the_table(problem,draw)
    base=polynomial_candidates(table["X"],table["y"])
    new=shape_candidates(table["X"],table["y"],"x0") if new_candidates is None else new_candidates
    incumbent=min(base,key=lambda c:c["table_error"])
    left=outcome(problem,table,base,incumbent,draw)
    right=outcome(problem,table,base+new,incumbent,draw,finite_first)
    return {"key":problem.key,"family":family,"reference":left["report"],"H4":left,"challenger":right,"added":new}


def fresh_projected(index: int, finite_first: bool = False, new_candidates: list[dict[str,Any]] | None = None) -> dict[str,Any]:
    rng=np.random.default_rng(216827+index)
    a=float(rng.uniform(.8,2.4))
    p=float(rng.uniform(.1,.8))
    q=float(rng.uniform(1,3))
    forms=(f"{a}*(x0-x1)**2/(1+((x0-x1)/{q})**2)",
           f"{a}*sin({p}*x0**2)+{q}/x1",
           f"{a}*log(x0+{p})*(x1+{q})",
           f"{a}*tanh(x0-{q})*sqrt(x1+{p})",
           f"{a}*sin(x0*x1/{q})",
           f"{a}*exp(-((x0-x1-{p})/{q})**2)",
           f"{a}*atan(x0*x1-{q})",
           f"{a}*x0*x1+{p}*x1**2")
    family=index%len(forms)
    problem=curriculum.Problem(f"R28-projected-fresh|{index}",forms[family],2,-1,.01)
    draw="R28-projected-fresh"
    table=evaluator.the_table(problem,draw)
    X,y=table["X"],table["y"]
    x,z=sp.symbols("x0 x1")
    scale=float(np.sqrt(np.mean(y*y)))
    base=[]
    for degree in range(1,5):
        powers=[(i,j) for i in range(degree+1) for j in range(degree+1-i)]
        A=np.column_stack([X[:,0]**i*X[:,1]**j for i,j in powers])
        coefs=np.linalg.lstsq(A,y,rcond=None)[0]
        expr=sum(float(c)*x**i*z**j for c,(i,j) in zip(coefs,powers,strict=True))
        err=float(np.sqrt(np.mean((A@coefs-y)**2))/scale)
        base.append({"law":str(expr),"table_error":err,"size":int(sp.count_ops(expr))+len(expr.atoms(sp.Float))})
    new=projected_candidates(X,y) if new_candidates is None else new_candidates
    incumbent=min(base,key=lambda c:c["table_error"])
    left=outcome(problem,table,base,incumbent,draw)
    right=outcome(problem,table,base+new,incumbent,draw,finite_first)
    return {"key":problem.key,"family":family,"reference":left["report"],"H4":left,"challenger":right,"added":new}


def summary(rows: list[dict[str,Any]]) -> dict[str,Any]:
    ref=[r["reference"] for r in rows]
    return {tag:evaluator.tally([r[tag]["report"] for r in rows],ref,[r[tag].get("asked",[]) for r in rows]) for tag in ("H4","challenger")}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--fresh",type=int,default=64)
    parser.add_argument("--projected",action="store_true")
    args=parser.parse_args()
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError("archive source pin changed")
    with zipfile.ZipFile(ARCHIVE) as z:
        old=json.loads(z.read("multi-confirm-first.json"))
    if hashlib.sha256(RIVALS.read_bytes()).hexdigest()!=old["sources"][str(RIVALS.relative_to(ROOT))]:
        raise ValueError("rival source pin changed")
    extras={r["problem_key"]:[c for c in r.get("arms",{}).get("with views",{}).get("candidates",[]) if c.get("view","plain")=="plain"] for r in json.loads(RIVALS.read_text())["rows"]}
    evaluator.problems()
    receipt: dict[str,Any]={"status":"development_only","archive_sha":ARCHIVE_SHA,"sets":{}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for group in ("traps3","round3"):
            path=ROOT/f"benchmarks/wrong_reports/{group}.json"
            if hashlib.sha256(path.read_bytes()).hexdigest()!=old["sources"][str(path.relative_to(ROOT))]:
                raise ValueError("source pin changed")
            source={r["problem_key"]:r for r in json.loads(path.read_text())["rows"]}
            all_rows=old["sets"][group]["rows"]
            work=[(source[r["problem_key"]],extras.get(r["problem_key"],[]),r["variants"]["H4"],evaluator.FIRST_DRAW) for r in all_rows if source[r["problem_key"]]["inputs"]==(2 if args.projected else 1)]
            rows=[]
            for row in pool.map(historical,work,chunksize=1):
                rows.append(row)
                if len(rows)%10==0:
                    print(group,len(rows),len(work),flush=True)
            selected={r["key"]:r for r in rows}
            whole=[selected.get(r["problem_key"],{"key":r["problem_key"],"reference":r["reference"],"H4":r["variants"]["H4"],"challenger":r["variants"]["H4"]}) for r in all_rows]
            receipt["sets"][group]={"eligible":summary(rows),"whole":summary(whole),"rows":rows}
            args.out.write_text(json.dumps(receipt,sort_keys=True,allow_nan=False))
            print(group,receipt["sets"][group]["whole"],flush=True)
        rows=list(pool.map(fresh_projected if args.projected else fresh,range(args.fresh),chunksize=1))
        receipt["sets"]["fresh"]={"summary":summary(rows),"rows":rows}
        args.out.write_text(json.dumps(receipt,sort_keys=True,allow_nan=False))
        print("fresh",receipt["sets"]["fresh"]["summary"],flush=True)


if __name__=="__main__":
    main()
