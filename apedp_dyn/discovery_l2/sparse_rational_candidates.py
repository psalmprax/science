"""Experimental, train-only sparse implicit rational geometry.

Status: experimental

Fits P(x0,x1)/Q(x0,x1) with a fixed denominator gauge. Variable projection
solves numerator coefficients for a candidate denominator. Deterministic
backward support elimination and an internal training split select proposals.
An exact rational arithmetic certificate checks their *representation*, not
the unknown law. Learned decimals remain floats for the existing gate.
"""
from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

Power = tuple[int,int]


def _monomial(power: Power) -> str:
    pieces=[f"x{i}" if n==1 else f"x{i}**{n}" for i,n in enumerate(power) if n]
    return "*".join(pieces) or "1"


def _poly_text(terms: list[tuple[Power,str]]) -> str:
    return "+".join(f"({coefficient})*({_monomial(power)})" for power,coefficient in terms)


def rational_representation_certificate(
    numerator: list[tuple[Power,str]], denominator: list[tuple[Power,str]], law: str,
) -> dict[str,Any]:
    """Independently compare exact decimal-rational expression on exact probes."""
    if not numerator or not denominator:
        raise ValueError("nonempty polynomial supports required")
    x0,x1=sp.symbols("x0 x1")
    a=sp.sympify(law,locals={"x0":x0,"x1":x1},rational=True)
    # Exact symbolic identity (cross multiply), not inferred physical truth.
    p=sum(sp.Rational(c)*x0**i*x1**j for (i,j),c in numerator)
    q=sum(sp.Rational(c)*x0**i*x1**j for (i,j),c in denominator)
    if q==0 or sp.cancel(a*q-p)!=0:
        raise ValueError("rational representation identity failed")
    checked=0
    for x,y in ((F(1),F(2)),(F(3,2),F(5,2)),(F(3),F(4)),(F(5),F(1)),(F(1,2),F(7))):
        def evaluate(terms: list[tuple[Power,str]],x: Fraction=x,y: Fraction=y) -> Fraction:
            return sum((F(c)*x**i*y**j for (i,j),c in terms),F(0))
        den=evaluate(denominator)
        if den==0:
            continue
        direct=evaluate(numerator)/den
        actual=a.subs({x0:sp.Rational(x.numerator,x.denominator),x1:sp.Rational(y.numerator,y.denominator)})
        if actual!=sp.Rational(direct.numerator,direct.denominator):
            raise ValueError("exact probe disagreement")
        checked+=1
    if checked<3:
        raise ValueError("too few nonpole exact probes")
    payload={"numerator":numerator,"denominator":denominator,"exact_probe_count":checked,
             "scope":"rational representation only; learned coefficients remain uncertain"}
    return {**payload,"sha256":hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()}


F=Fraction


def sparse_rational_candidates(X: np.ndarray,y: np.ndarray,*,limit: int=4) -> list[dict[str,Any]]:
    """Bounded rational candidate search; no truth or external queries accessed."""
    X,y=np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    if type(limit) is not int or not 1<=limit<=4 or X.ndim!=2 or X.shape[1]!=2 or y.shape!=(len(X),) or len(X)<80:
        raise ValueError("invalid bounded two-input table")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("nonfinite training values")
    with np.errstate(over="ignore",invalid="ignore"):
        scale=float(np.sqrt(np.mean(y*y)))
    if scale<=0 or not math.isfinite(scale):
        return []
    valid=np.arange(len(y))%5==0
    train=~valid
    z=y/scale
    powers=[(i,j) for degree in range(4) for i in range(degree+1) for j in (degree-i,)]
    with np.errstate(over="ignore",invalid="ignore"):
        A=np.column_stack([X[:,0]**i*X[:,1]**j for i,j in powers])
        col_scale=np.sqrt(np.mean(A[train]**2,axis=0))
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(col_scale)) or np.any(col_scale<=1e-14):
        return []
    B=A/col_scale
    found: list[tuple[float,list[int],list[int],np.ndarray,np.ndarray]]=[]

    def fit(ps: list[int],qs: list[int]) -> tuple[float,np.ndarray,np.ndarray]|None:
        # First denominator coordinate is the exact algebraic gauge, fixed
        # only to identify coefficients. Other entries are inferred floats.
        P=B[:,ps]
        Q=B[:,qs]
        try:
            if len(qs)>1:
                raw=np.linalg.lstsq(np.column_stack((P[train],-z[train,None]*Q[train,1:])),
                                      z[train]*Q[train,0],rcond=None)[0]
                start=np.clip(raw[len(ps):],-30,30)
            else:
                start=np.zeros(0)
            def project(q: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
                denom=Q[:,0]+Q[:,1:]@q
                if np.any(np.abs(denom[train])<1e-8):
                    return np.full(len(z),1e5),np.zeros(len(ps))
                with np.errstate(all="ignore"):
                    M=P/denom[:,None]
                if not np.all(np.isfinite(M[train])):
                    return np.full(len(z),1e5),np.zeros(len(ps))
                p=np.linalg.lstsq(M[train],z[train],rcond=None)[0]
                return M@p-z,p
            q=start
            if len(qs)>1:
                result=least_squares(lambda v:project(v)[0][train],start,bounds=(-40,40),max_nfev=45)
                q=result.x
            residual,p=project(q)
            if not np.all(np.isfinite(residual)) or np.max(np.abs(residual))>=1e4:
                return None
            # Same training split across structures; no wider rows or external
            # observations are accessed. Penalize the number of free parameters.
            train_error=float(np.sqrt(np.mean(residual[train]**2)))
            validation_error=float(np.sqrt(np.mean(residual[valid]**2)))
            score=len(y)*math.log(max(train_error,validation_error,1e-12))+(len(ps)+len(qs)-1)*math.log(len(y))
            return score,p,np.concatenate(([1.0],q))
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            return None

    for dp,dq in ((1,1),(2,1),(1,2),(2,2),(3,2),(2,3),(3,3)):
        ps=[i for i,power in enumerate(powers) if sum(power)<=dp]
        qs=[i for i,power in enumerate(powers) if sum(power)<=dq]
        # Choose a well-scaled gauge via a homogeneous linear pilot. Both the
        # constant pivot and strongest nonconstant pivot are viable starts.
        try:
            _,_,vt=np.linalg.svd(np.column_stack((B[train][:,ps],-z[train,None]*B[train][:,qs])),full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        strongest=qs[int(np.argmax(np.abs(vt[-1,len(ps):])))]
        for pivot in dict.fromkeys((0,strongest)):
            active_p=ps.copy()
            active_q=[pivot,*[j for j in qs if j!=pivot]]
            while active_p and active_q:
                fitted=fit(active_p,active_q)
                if fitted is None:
                    break
                score,p,q=fitted
                if len(active_q)>1 or active_q[0]!=0:
                    found.append((score,active_p.copy(),active_q.copy(),p,q))
                removals=[(abs(float(c)),"p",i) for i,c in enumerate(p)] if len(active_p)>1 else []
                removals.extend((abs(float(c)),"q",i) for i,c in enumerate(q) if i>0)
                if not removals:
                    break
                _,side,index=min(removals)
                if side=="p":
                    active_p.pop(index)
                else:
                    active_q.pop(index)
    records=[]
    seen=set()
    for _,ps,qs,p,q in sorted(found,key=lambda entry:entry[0]):
        gauge=col_scale[qs[0]]
        pn=[(powers[j],repr(float(c*scale*gauge/col_scale[j]))) for j,c in zip(ps,p,strict=True)]
        qn=[(powers[j],"1" if idx==0 else repr(float(c*gauge/col_scale[j]))) for idx,(j,c) in enumerate(zip(qs,q,strict=True))]
        law=f"({_poly_text(pn)})/({_poly_text(qn)})"
        if law in seen:
            continue
        seen.add(law)
        try:
            proof=rational_representation_certificate(pn,qn,law)
            expr=sp.sympify(law)
            numer=A[:,ps]@np.array([float(c) for _,c in pn])
            denom=A[:,qs]@np.array([float(c) for _,c in qn])
            with np.errstate(all="ignore"):
                error=float(np.sqrt(np.mean(((numer/denom-y)/scale)**2)))
            if not math.isfinite(error):
                continue
        except (ArithmeticError,ValueError,TypeError):
            continue
        records.append({"law":law,"size":int(sp.count_ops(expr))+len(expr.atoms(sp.Float)),
                        "table_error":error,"origin":"sparse_rational","representation_certificate":proof})
        if len(records)==limit:
            break
    return records
