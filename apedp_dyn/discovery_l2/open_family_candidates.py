"""Experimental bounded open-family expression search.

Status: experimental

This is a deterministic compositional grammar, not a list of target laws.
All proposal fitting/ranking uses a split of the training table only.
No external measurements, known truth, or test data enter this module.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Term:
    text: str
    values: np.ndarray
    size: int
    root: str


def open_family_candidates(X: np.ndarray,y: np.ndarray,*,limit: int=4) -> list[dict[str,Any]]:
    """Search a fixed real-valued expression grammar, fit/rank at most four outputs."""
    X,y=np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    if type(limit) is not int or not 1<=limit<=4 or X.ndim!=2 or X.shape[1]!=2 or y.shape!=(len(X),) or len(X)<40:
        raise ValueError("invalid bounded two-input table")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("nonfinite training values")
    scale=float(np.sqrt(np.mean(y*y)))
    if scale<=0 or not math.isfinite(scale):
        return []
    valid=np.arange(len(y))%5==0
    train=~valid
    z=y/scale
    found: list[tuple[float,dict[str,Any]]]=[]
    seen: set[bytes]=set()
    # Grammar primitives are admitted only when finite and nonconstant on
    # every input row. The rounded normalized fingerprint collapses numeric
    # affine-equivalent basis terms without comparing any truth values.
    def term(text: str,v: np.ndarray,size: int,root: str) -> Term|None:
        v=np.asarray(v,dtype=float)
        if size>15 or v.shape!=y.shape or not np.all(np.isfinite(v)) or np.max(np.abs(v))>1e12:
            return None
        spread=float(np.std(v[train]))
        if spread<=1e-12:
            return None
        w=(v-float(np.mean(v[train])))/spread
        pivot=int(np.argmax(np.abs(w)))
        key=hashlib.sha256(np.round(w*np.sign(w[pivot]),10).tobytes()).digest()
        if key in seen:
            return None
        seen.add(key)
        return Term(text,v,size,root)

    def fitted(A: np.ndarray,texts: list[str],size: int) -> float:
        coef=np.linalg.lstsq(A[train],z[train],rcond=None)[0]
        residual=A@coef-z
        validation=float(np.sqrt(np.mean(residual[valid]**2)))
        train_error=float(np.sqrt(np.mean(residual[train]**2)))
        criterion=len(y)*math.log(max(validation,train_error,1e-12))+size*math.log(len(y))
        law=sp.expand(sum(float(c*scale)*sp.sympify(t) for c,t in zip(coef,texts,strict=True)))
        actual_size=int(sp.count_ops(law))+len(law.atoms(sp.Float))
        found.append((criterion,{"law":str(law),"size":actual_size,"table_error":float(np.sqrt(np.mean(residual**2))),"origin":"open_family"}))
        return criterion

    def rank(t: Term) -> float:
        bare=fitted(t.values[:,None],[t.text],t.size+1)
        affine=fitted(np.column_stack((t.values,np.ones(len(y)))),[t.text,"1"],t.size+3)
        return min(bare,affine)

    x0=term("x0",X[:,0],1,"leaf")
    x1=term("x1",X[:,1],1,"leaf")
    seeds=[t for t in (x0,x1) if t is not None]
    if not seeds:
        return []
    scored=[(rank(t),t) for t in seeds]
    beam=seeds
    unary: tuple[tuple[str,Callable[...,Any],Callable[[str],str]],...]=(
        ("square",np.square,lambda a:f"({a})**2"),
        ("cube",lambda a:a**3,lambda a:f"({a})**3"),
        ("reciprocal",lambda a:1/a,lambda a:f"1/({a})"),
        ("sqrt",np.sqrt,lambda a:f"sqrt({a})"),
        ("log",np.log,lambda a:f"log({a})"),
        ("exp",np.exp,lambda a:f"exp({a})"),
        ("sin",np.sin,lambda a:f"sin({a})"),
        ("cos",np.cos,lambda a:f"cos({a})"),
        ("tanh",np.tanh,lambda a:f"tanh({a})"),
        ("atan",np.arctan,lambda a:f"atan({a})"),
    )
    binary=(("+",np.add),("-",np.subtract),("*",np.multiply),("/",np.divide))
    # Two compositional layers; diversity quota preserves alternative
    # root operators instead of collapsing the beam to one family.
    for _ in range(2):
        next_terms=[]
        with np.errstate(all="ignore"):
            for a in beam:
                for root,fn,render in unary:
                    t=term(render(a.text),fn(a.values),a.size+1,root)
                    if t is not None:
                        next_terms.append(t)
                for b in seeds+beam:
                    for op,fn in binary:
                        if op in ("+","*") and a.text>b.text:
                            continue
                        t=term(f"({a.text}){op}({b.text})",fn(a.values,b.values),a.size+b.size+1,op)
                        if t is not None:
                            next_terms.append(t)
        scores=[(rank(t),t) for t in next_terms]
        scored.extend(scores)
        roots: dict[str,int]={}
        beam=[]
        for _,t in sorted(scores,key=lambda q:(q[0],q[1].text)):
            if roots.get(t.root,0)>=3:
                continue
            beam.append(t)
            roots[t.root]=roots.get(t.root,0)+1
            if len(beam)==18:
                break
        if not beam:
            break
    # Open sum of two different grammar terms, using variable-projected
    # linear coefficients and internal validation only.
    shortlist=[t for _,t in sorted(scored,key=lambda q:(q[0],q[1].text))[:12]]
    for i,a in enumerate(shortlist):
        for b in shortlist[i+1:]:
            fitted(np.column_stack((a.values,b.values)),[a.text,b.text],a.size+b.size+3)
    # Parameterized unary composition on diverse learned structures.
    diverse=[]
    used=set()
    for _,t in sorted(scored,key=lambda q:(q[0],q[1].text)):
        if t.root in used:
            continue
        diverse.append(t)
        used.add(t.root)
        if len(diverse)==8:
            break
    for t in diverse:
        lo,hi=float(t.values[train].min()),float(t.values[train].max())
        width=hi-lo
        if width<=1e-12:
            continue
        v=(t.values-lo)/width
        for name,fn in (("sin",np.sin),("tanh",np.tanh),("atan",np.arctan)):
            def fit(p: np.ndarray,fn: Callable[...,Any]=fn,v: np.ndarray=v) -> tuple[np.ndarray,float]:
                w=np.asarray(fn(p[0]*v+p[1]),dtype=float)
                denom=float(w[train]@w[train])
                a=float(w[train]@z[train]/denom) if denom>1e-20 else 0.0
                return a*w-z,a
            for start in ((1.,0.),(4.,-1.),(9.,0.)):
                result=least_squares(lambda p:fit(p)[0][train],start,bounds=((.02,-20),(18,20)),max_nfev=80)
                residual,amplitude=fit(result.x)
                k=float(result.x[0])/width
                offset=float(result.x[1])-float(result.x[0])*lo/width
                law=sp.sympify(f"({amplitude*scale:.16g})*{name}(({k:.16g})*({t.text})+({offset:.16g}))")
                size=int(sp.count_ops(law))+len(law.atoms(sp.Float))
                err=float(np.sqrt(np.mean(residual**2)))
                score=len(y)*math.log(max(float(np.sqrt(np.mean(residual[valid]**2))),float(np.sqrt(np.mean(residual[train]**2))),1e-12))+size*math.log(len(y))
                found.append((score,{"law":str(law),"size":size,"table_error":err,"origin":"open_family"}))
    result_records=[]
    seen_laws=set()
    for _,record in sorted(found,key=lambda q:(q[0],q[1]["law"])):
        if record["law"] in seen_laws:
            continue
        seen_laws.add(record["law"])
        result_records.append(record)
        if len(result_records)==limit:
            break
    return result_records
