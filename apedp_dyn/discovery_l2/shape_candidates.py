"""Experimental, train-only bounded nonlinear shape proposals.

Status: experimental

The caller retains its original candidates and verification route. This module
does not inspect truth, holdout rows, or external measurement results.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

# Bounds expressed in table widths, not in generator-specific parameter values.
_SHAPES: tuple[tuple[str, Callable[..., Any], tuple[float, ...], tuple[float, ...], tuple[tuple[float, ...], ...]], ...] = (
    ("{a}*tanh(({x}-{p})/{q})", lambda x,p,q: np.tanh((x-p)/q), (-1,.08), (2,4), ((0,.5),(.5,.4),(1,.5))),
    ("{a}/(1+exp(-({x}-{p})/{q}))", lambda x,p,q: 1/(1+np.exp(np.clip(-(x-p)/q,-700,700))), (-1,.08), (2,4), ((0,.5),(.5,.4),(1,.5))),
    ("{a}*({x}-{p})/sqrt(1+(({x}-{p})/{q})**2)", lambda x,p,q: (x-p)/np.sqrt(1+((x-p)/q)**2), (-2,.05), (2,8), ((-.25,.3),(-.25,1.),(0,3.))),
    ("{a}*({x}-{p})*exp(-({x}-{p})/{q})", lambda x,p,q: (x-p)*np.exp(-(x-p)/q), (-2,.05), (2,8), ((-.25,.3),(-.25,1.),(0,3.))),
    ("{a}*exp(-{x}/{p})", lambda x,p: np.exp(-x/p), (.05,), (8,), ((.3,),(1.,),(3.,))),
    ("{a}*sqrt({x}-{p})", lambda x,p: np.sqrt(x-p), (-4,), (-.0001,), ((-1.,),(-.1,),(-.01,))),
    ("{a}*log({x}-{p})", lambda x,p: np.log(x-p), (-4,), (-.0001,), ((-1.,),(-.1,),(-.01,))),
    ("{a}/({x}-{p})", lambda x,p: 1/(x-p), (-4,), (-.0001,), ((-1.,),(-.1,),(-.01,))),
    ("{a}*sin({p}*{x}+{q})", lambda x,p,q: np.sin(p*x+q), (.05,-math.pi), (8,math.pi), ((.5,0),(2,0),(4,1))),
    ("{a}*sin({p}*{x}**2+{q})", lambda x,p,q: np.sin(p*x*x+q), (.05,-math.pi), (8,math.pi), ((.5,0),(2,0),(4,1))),
)


def shape_candidates(X: np.ndarray, y: np.ndarray, name: str, *, limit: int = 4) -> list[dict[str, Any]]:
    """Propose at most four shapes using a bounded multi-start variable projection."""
    if type(limit) is not int or not 1 <= limit <= 4 or name != "x0":
        raise ValueError("supported shape interface is one x0 input and limit 1..4")
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[1] != 1 or y.shape != (len(X),) or len(X) < 20:
        raise ValueError("invalid single-input training table")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("nonfinite training values")
    lo, hi = float(X.min()), float(X.max())
    width = hi-lo
    scale = float(np.sqrt(np.mean(y*y)))
    if width <= 0 or scale <= 0 or not math.isfinite(scale):
        return []
    x = (X[:,0]-lo)/width
    z = y/scale
    records: list[tuple[float,dict[str,Any]]] = []
    text_x = f"(({name}-{lo:.16g})/{width:.16g})"
    for template, basis, lower, upper, starts in _SHAPES:
        # Amplitude is eliminated analytically; parameter conditioning is checked
        # later by the existing discovery gate, not inferred from a solver status.
        def fit(theta: np.ndarray, basis: Callable[..., Any] = basis) -> tuple[np.ndarray,float]:
            v = np.asarray(basis(x,*theta),dtype=float)
            vv = float(v@v)
            a = float(v@z/vv) if vv > 1e-20 else 0.0
            return v*a-z,a
        best: tuple[float,np.ndarray,float] | None = None
        for start in starts:
            result = least_squares(lambda theta: fit(theta)[0],start,bounds=(lower,upper),max_nfev=100)
            residual,amp=fit(result.x)
            error=float(np.sqrt(np.mean(residual*residual)))
            if np.isfinite(error) and (best is None or error < best[0]):
                best=(error,result.x,amp)
        if best is None:
            continue
        error,theta,amp=best
        law=template.format(a=f"{amp*scale:.16g}",x=text_x,p=f"{theta[0]:.16g}",q=f"{theta[-1]:.16g}")
        expr=sp.sympify(law)
        size=int(sp.count_ops(expr))+len(expr.atoms(sp.Float))
        # Fixed description-length ranking, only training residuals.
        criterion=len(y)*math.log(max(error,1e-12))+size*math.log(len(y))
        records.append((criterion,{"law":str(expr),"size":size,"table_error":error,"origin":"shape_candidate"}))
    return [record for _,record in sorted(records,key=lambda item:(item[0],item[1]["law"]))[:limit]]


def projected_candidates(X: np.ndarray, y: np.ndarray, *, limit: int = 4) -> list[dict[str,Any]]:
    """Bounded two-input ridge/separable geometry, learned only on training rows."""
    X,y=np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    if type(limit) is not int or not 1<=limit<=4 or X.ndim!=2 or X.shape[1]!=2 or y.shape!=(len(X),) or len(X)<20:
        raise ValueError("invalid two-input table")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("nonfinite training values")
    scale=float(np.sqrt(np.mean(y*y)))
    if scale<=0 or not math.isfinite(scale) or np.any(np.ptp(X,axis=0)<=0):
        return []
    z=y/scale
    found: list[tuple[float,dict[str,Any]]]=[]

    def try_model(fn: Callable[[np.ndarray],tuple[np.ndarray,list[str]]],
                  bounds: tuple[list[float],list[float]], starts: list[list[float]]) -> None:
        def fit(theta: np.ndarray) -> tuple[np.ndarray,np.ndarray,list[str]]:
            with np.errstate(over="raise",invalid="raise",divide="raise"):
                A,terms=fn(theta)
            if not np.all(np.isfinite(A)):
                raise ValueError("nonfinite projected basis")
            coef=np.linalg.lstsq(A,z,rcond=None)[0]
            return A@coef-z,coef,terms
        best: tuple[float,np.ndarray,list[str]] | None=None
        for start in starts:
            try:
                result=least_squares(lambda theta: fit(theta)[0],start,bounds=bounds,max_nfev=60)
                residual,coef,terms=fit(result.x)
            except (ValueError,FloatingPointError,np.linalg.LinAlgError):
                continue  # invalid numerical basis, not evidence for a candidate
            error=float(np.sqrt(np.mean(residual*residual)))
            if np.isfinite(error) and (best is None or error<best[0]):
                best=(error,coef,terms)
        if best is None:
            return
        error,coef,terms=best
        law=sp.sympify("+".join(f"({float(c)*scale:.16g})*({t})" for c,t in zip(coef,terms,strict=True)))
        size=int(sp.count_ops(law))+len(law.atoms(sp.Float))
        criterion=len(y)*math.log(max(error,1e-12))+size*math.log(len(y))
        found.append((criterion,{"law":str(law),"size":size,"table_error":error,"origin":"projected_candidate"}))

    for v,expr in ((X[:,0]-X[:,1],"(x0-x1)"),(X[:,0]+X[:,1],"(x0+x1)")):
        w=float(np.ptp(v))
        if w<=0:
            continue
        def ridge(theta: np.ndarray,v: np.ndarray=v,expr: str=expr) -> tuple[np.ndarray,list[str]]:
            q=float(theta[0])
            return (v*v/(1+(v/q)**2))[:,None],[f"{expr}**2/(1+({expr}/{q:.16g})**2)"]
        try_model(ridge,([.02*w],[8*w]),[[.3*w],[w]])

    # Smooth elementary basis and separable product/sum forms. Parameters are
    # directly in measured coordinates, which avoids redundant fitted offsets.
    for i,j in ((0,1),(1,0)):
        v,u=X[:,i],X[:,j]
        x,t=f"x{i}",f"x{j}"
        width=float(np.ptp(v))
        low=float(v.min())
        uwidth=float(np.ptp(u))
        ulow=float(u.min())
        f_specs=(
            ("log",lambda p,v=v: np.log(v-p[0]),lambda p,x=x:f"log({x}-{p[0]:.16g})",
             [low-4*width],[low-.0001*width],[[low-.2*width],[low-width]]),
            ("sqrt",lambda p,v=v: np.sqrt(v-p[0]),lambda p,x=x:f"sqrt({x}-{p[0]:.16g})",
             [low-4*width],[low-.0001*width],[[low-.2*width],[low-width]]),
            ("recip",lambda p,v=v: 1/(v-p[0]),lambda p,x=x:f"1/({x}-{p[0]:.16g})",
             [low-4*width],[low-.0001*width],[[low-.2*width],[low-width]]),
            ("chirp",lambda p,v=v: np.sin(p[0]*v*v+p[1]),lambda p,x=x:f"sin({p[0]:.16g}*{x}**2+{p[1]:.16g})",
             [.001/width**2,-math.pi],[10/width**2,math.pi],[[1/width**2,0],[4/width**2,0]]),
            ("tanh",lambda p,v=v: np.tanh(p[0]*v+p[1]),lambda p,x=x:f"tanh({p[0]:.16g}*{x}+{p[1]:.16g})",
             [.01/width,-20],[20/width,20],[[1/width,0],[4/width,-2]]),
            ("exp",lambda p,v=v: np.exp(-v/p[0]),lambda p,x=x:f"exp(-{x}/{p[0]:.16g})",
             [.05*width],[8*width],[[.4*width],[1.5*width]]),
            ("knee",lambda p,v=v: v/np.sqrt(1+(v/p[0])**2),lambda p,x=x:f"{x}/sqrt(1+({x}/{p[0]:.16g})**2)",
             [.05*width],[8*width],[[.4*width],[1.5*width]]),
        )
        for _,f,ft,fl,fh,fs in f_specs:
            for g_kind in ("linear","sqrt","recip"):
                for mode in ("add","mul"):
                    # Each closure binds every changing loop value, and each
                    # nonlinear solve uses exactly the table's residuals.
                    def model(p: np.ndarray,f: Callable[...,Any]=f,ft: Callable[...,str]=ft,fl: list[float]=fl,
                              g_kind: str=g_kind,mode: str=mode,u: np.ndarray=u,t: str=t) -> tuple[np.ndarray,list[str]]:
                        fv=np.asarray(f(p[:len(fl)]),dtype=float)
                        text=ft(p[:len(fl)])
                        if g_kind=="linear":
                            gv,gt=u,t
                        elif g_kind=="sqrt":
                            shift=float(p[-1])
                            gv,gt=np.sqrt(u-shift),f"sqrt({t}-{shift:.16g})"
                        else:
                            gv,gt=1/u,f"1/{t}"
                        if mode=="add":
                            return np.column_stack((fv,gv)),[text,gt]
                        if g_kind=="linear":
                            return np.column_stack((fv*gv,fv)),[f"({text})*({gt})",text]
                        return (fv*gv)[:,None],[f"({text})*({gt})"]
                    bounds=([*fl, ulow-4*uwidth],[*fh, ulow-.0001*uwidth]) if g_kind=="sqrt" else (fl,fh)
                    starts=[[*s, ulow-uwidth] for s in fs] if g_kind=="sqrt" else fs
                    if g_kind=="recip" and np.any(u==0):
                        continue
                    try_model(model,bounds,starts)
        # Dual rate plus a smooth independent channel, common in multiscale laws.
        def dual(p: np.ndarray,v: np.ndarray=v,u: np.ndarray=u,x: str=x,t: str=t) -> tuple[np.ndarray,list[str]]:
            p0,p1,s=map(float,p)
            return np.column_stack((np.exp(-v/p0),np.exp(-v/p1),np.sqrt(u-s))),[f"exp(-{x}/{p0:.16g})",f"exp(-{x}/{p1:.16g})",f"sqrt({t}-{s:.16g})"]
        try_model(dual,([.05*width,.05*width,ulow-4*uwidth],[8*width,8*width,ulow-.0001*uwidth]),
                  [[.3*width,1.5*width,ulow-uwidth]])
    return [record for _,record in sorted(found,key=lambda item:(item[0],item[1]["law"]))[:limit]]
