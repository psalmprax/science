"""Experimental, train-only joint-coordinate geometry candidates.

Status: experimental

Searches a small fixed library of scalar invariants of two inputs and six
bounded nonlinear response families. Linear amplitudes are projected out.
This module is not used by the production discovery path or gate.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import least_squares


def ridge_geometry_candidates(X: np.ndarray, y: np.ndarray, *, limit: int = 2) -> list[dict[str,Any]]:
    """Construct at most two train-only candidates from generic joint invariants."""
    X,y=np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    if type(limit) is not int or not 1<=limit<=2 or X.ndim!=2 or X.shape[1]!=2 or y.shape!=(len(X),) or len(X)<20:
        raise ValueError("invalid bounded two-input table")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("nonfinite training values")
    with np.errstate(over="ignore",invalid="ignore"):
        scale=float(np.sqrt(np.mean(y*y)))
    if scale<=0 or not math.isfinite(scale):
        return []
    x,u=X.T
    z=y/scale
    found: list[tuple[float,dict[str,Any]]]=[]
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        invariants=[
            (x+u,"(x0+x1)"),
            (x-u,"(x0-x1)"),
            (x*u,"(x0*x1)"),
            (x*x+u*u,"(x0**2+x1**2)"),
        ]
        if np.all(u!=0):
            invariants.append((x/u,"(x0/x1)"))
    # Candidate functions use normalized coordinates during fitting, but the
    # rendered law has only the identifiable physical-coordinate parameters.
    for raw,expr in invariants:
        if not np.all(np.isfinite(raw)):
            continue
        lo,hi=float(raw.min()),float(raw.max())
        width=hi-lo
        if width<=1e-14 or not math.isfinite(width):
            continue
        r=(raw-lo)/width

        def line(p: np.ndarray, template: str, expr: str=expr, lo: float=lo, width: float=width) -> str:
            k,b=float(p[0])/width,float(p[1])-float(p[0])*lo/width
            return template.format(t=f"({k:.16g}*{expr}+({b:.16g}))")

        def central(p: np.ndarray, template: str, expr: str=expr,lo: float=lo,width: float=width) -> str:
            center=lo+width*float(p[0])
            radius=width*float(p[1])
            return template.format(t=f"(({expr}-({center:.16g}))/{radius:.16g})")

        specs: tuple[tuple[Callable[...,Any],Callable[[np.ndarray],str],tuple[float,float],tuple[float,float],tuple[tuple[float,float],...]],...]=(
            (lambda p,r=r:np.sin(p[0]*r+p[1]),partial(line,template="sin({t})"),
             (.025,-2*math.pi),(18,2*math.pi),((1,0),(3,0),(7,1),(12,0))),
            (lambda p,r=r:np.arctan(p[0]*r+p[1]),partial(line,template="atan({t})"),
             (.025,-20),(20,20),((1,0),(4,-2),(8,-4))),
            (lambda p,r=r:np.tanh(p[0]*r+p[1]),partial(line,template="tanh({t})"),
             (.025,-20),(20,20),((1,0),(4,-2),(8,-4))),
            (lambda p,r=r:np.exp(-((r-p[0])/p[1])**2),partial(central,template="exp(-{t}**2)"),
             (-1,.025),(2,5),((0,.3),(.5,.3),(1,.5),(.5,2))),
            (lambda p,r=r:((r-p[0])/p[1])**2/(1+((r-p[0])/p[1])**2),partial(central,template="{t}**2/(1+{t}**2)"),
             (-1,.025),(2,5),((0,.3),(.5,.3),(1,.5),(.5,2))),
            (lambda p,r=r:np.logaddexp(0,p[0]*r+p[1]),partial(line,template="log(1+exp({t}))"),
             (.025,-20),(20,20),((1,0),(4,-2),(8,-4))),
        )
        for basis,render,lower,upper,starts in specs:
            def fit(p: np.ndarray,basis: Callable[...,Any]=basis) -> tuple[np.ndarray,float]:
                v=np.asarray(basis(p),dtype=float)
                vv=float(v@v)
                a=float(v@z/vv) if vv>1e-20 else 0.0
                return a*v-z,a
            best: tuple[float,np.ndarray,float]|None=None
            for start in starts:
                try:
                    result=least_squares(lambda p:fit(p)[0],start,bounds=(lower,upper),max_nfev=100)
                    residual,amp=fit(result.x)
                except (ValueError,FloatingPointError,np.linalg.LinAlgError):
                    continue
                error=float(np.sqrt(np.mean(residual*residual)))
                if math.isfinite(error) and (best is None or error<best[0]):
                    best=(error,result.x,amp)
            if best is None:
                continue
            error,theta,amp=best
            law=sp.sympify(f"({amp*scale:.16g})*({render(theta)})")
            size=int(sp.count_ops(law))+len(law.atoms(sp.Float))
            criterion=len(y)*math.log(max(error,1e-12))+size*math.log(len(y))
            found.append((criterion,{"law":str(law),"size":size,"table_error":error,"origin":"ridge_geometry"}))
    return [record for _,record in sorted(found,key=lambda item:(item[0],item[1]["law"]))[:limit]]
