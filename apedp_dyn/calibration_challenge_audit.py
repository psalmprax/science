"""Audit-only calibration-first new-point challenge with matched random arm."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from apedp_dyn.domain_aware_parameter_audit import calibration, variable_project
from apedp_dyn.independent_equation_audit import (
    HIGH,
    LOW,
    AuditConfig,
    Expression,
    gaussian_cutoff,
    load_cases,
    load_config,
    noise_scale,
    seed,
)
from apedp_dyn.independent_parameter_audit import (
    FrozenShape,
    _clean,
    covariance_score,
    fit_linear,
    fixed_score,
)

TAG="apedp-r30-calibration-only-challenge-v1"
POOL=4096
BUDGET=256
NEIGHBORS=40


def rng_for(key:str,tag:str)->np.random.Generator:
    return np.random.default_rng(seed(TAG,key,tag))


def local_quadratic(x:np.ndarray,y:np.ndarray,points:np.ndarray)->np.ndarray:
    """Independent local polynomial interpolation fitted on shape observations."""
    distances,idx=cKDTree(x).query(points,k=NEIGHBORS)
    offsets=(x[idx]-points[:,None,:])/np.maximum(distances[:,-1,None,None],1e-12)
    columns=[np.ones(offsets.shape[:2])]
    columns.extend(offsets[:,:,i] for i in range(x.shape[1]))
    columns.extend(offsets[:,:,i]*offsets[:,:,j] for i in range(x.shape[1]) for j in range(i,x.shape[1]))
    a=np.stack(columns,axis=2)
    normal=np.einsum("nki,nkj->nij",a,a)
    penalty=np.eye(a.shape[2])*1e-8
    penalty[0,0]=0
    rhs=np.einsum("nki,nk->ni",a,y[idx])
    coefficients=np.linalg.solve(normal+penalty,rhs[...,None])[...,0]
    value = np.asarray(coefficients[:,0])
    if not isinstance(value, np.ndarray):
        raise TypeError("expected a NumPy array result")
    return value


def design_points(shape:FrozenShape,p:dict[str,float],x_shape:np.ndarray,y_shape:np.ndarray,pool:np.ndarray,sigma:float,key:str,domain:str)->dict[str,np.ndarray]:
    """No amplitude split or truth is accessible in this selection interface."""
    provisional=fit_linear(shape.design(x_shape,p),y_shape,sigma)
    predictions=shape.design(pool,p)@provisional.coef
    alternative=local_quadratic(x_shape,y_shape,pool)
    discrepancy=np.where(np.isfinite(predictions)&np.isfinite(alternative),np.abs(predictions-alternative)/sigma,np.inf)
    return {"disagreement":np.argsort(-discrepancy,kind="stable"),"random":rng_for(key,"random-"+domain).permutation(len(pool))}


def eligible_points(pool:np.ndarray,order:np.ndarray,truth:Expression,cap:float|None)->tuple[np.ndarray,np.ndarray,int]:
    x=[]
    clean=[]
    attempts=0
    for i in order:
        point=pool[i]
        v=truth(tuple(map(float,point)))
        attempts+=1
        if np.isfinite(v) and (cap is None or abs(v)<=cap):
            x.append(point)
            clean.append(v)
        if len(x)==BUDGET:
            break
    return np.asarray(x),np.asarray(clean),attempts


def audit_case(case:dict[str,Any],cfg:AuditConfig,alpha:float)->dict[str,Any]:
    key=case["problem_key"]
    truth=Expression(case["truth"],case["inputs"])
    sigma=noise_scale(case,truth)
    xs,ys,_=calibration(truth,key,case["inputs"],sigma,"wide-shape",cfg,True)
    xa,ya,_=calibration(truth,key,case["inputs"],sigma,"wide-amplitude",cfg,True)
    try:
        shape=FrozenShape(case["law"],case["inputs"])
        p,_=variable_project(shape,xs,ys,sigma)
        # Independent amplitude fit; must not supply any point selection data.
        fit=fit_linear(shape.design(xa,p),ya,sigma)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return {"problem_key":key,"recorded_counted":case["recorded_counted"],"refusal":str(exc),"panels":[]}
    cap=cfg.cap*np.max(np.abs(_clean(truth,xs[:len(xs)//2])))
    panels: list[dict[str, Any]]=[]
    for domain,lower,upper,upper_cap in (("inside",LOW,HIGH,None),("wider",max(LOW/2,LOW-cfg.widen*(HIGH-LOW)),HIGH+cfg.widen*(HIGH-LOW),cap)):
        pool=rng_for(key,"pool-"+domain).uniform(lower,upper,(POOL,case["inputs"]))
        try:
            designs=design_points(shape,p,xs,ys,pool,sigma,key,domain)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            return {"problem_key":key,"recorded_counted":case["recorded_counted"],"refusal":str(exc),"panels":panels}
        for name,order in designs.items():
            xx,cc,attempts=eligible_points(pool,order,truth,upper_cap)
            panel={"domain":domain,"arm":name,"attempts":attempts,"eligible":len(xx)}
            if len(xx)!=BUDGET:
                panels.append({**panel,"status":"REFUSED","reason":"insufficient source-eligible points"})
                continue
            y=cc+sigma*rng_for(key,"noise-"+domain+"-"+name).standard_normal(len(cc))
            cutoff=gaussian_cutoff(len(xx),alpha)
            try:
                q=covariance_score(shape.design(xx,p),y,fit,sigma)
                q.pop("predictions")
                panels.append({**panel,"status":"TESTED",**q,"cutoff":cutoff,"rejected":bool(q["score"]>cutoff),"truth_control_rejected":bool(fixed_score(cc,y,sigma)>cutoff),"offset_control_rejected":bool(fixed_score(cc+8*sigma,y,sigma)>cutoff)})
            except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                panels.append({**panel,"status":"REFUSED","reason":str(exc)})
    return {"problem_key":key,"recorded_counted":case["recorded_counted"],"panels":panels}


def arm_state(row:dict[str,Any],arm:str)->str:
    panels=[p for p in row["panels"] if p["arm"]==arm]
    if len(panels)!=2 or any(p["status"]!="TESTED" for p in panels):
        return "REFUSED"
    return "REJECTED" if any(p["rejected"] for p in panels) else "NOT_REJECTED"


def run(root:Path)->dict[str,Any]:
    cfg=load_config(root)
    cases,coverage=load_cases(root)
    alpha=(1-cfg.confidence)/(len(cases)*2*2*2)
    rows=[audit_case(c,cfg,alpha) for c in cases]
    counts={}
    for arm in ("random","disagreement"):
        q=Counter((r["recorded_counted"],arm_state(r,arm)) for r in rows)
        counts[arm]=[{"old_label":k,"status":v,"count":n} for (k,v),n in sorted(q.items())]
    panels=[p for r in rows for p in r["panels"] if p["status"]=="TESTED"]
    return {"status":"AUDIT_ONLY_DISCLOSED_SYNTHETIC_PROSPECTIVE_CHALLENGE","base_stage":"ca6efcc7a4d512dd809dbf04da2e00229a416de4","coverage":coverage,"plan":{"seed_tag":TAG,"pool":POOL,"budget":BUDGET,"neighbors":NEIGHBORS,"alpha_per_test":alpha},
            "summary":{"reports":len(rows),"testable_panels":len(panels),"truth_control_failures":sum(p["truth_control_rejected"] for p in panels),"offset_control_rejections":sum(p["offset_control_rejected"] for p in panels),"by_old_label":counts,"source_attempts":{a:sum(p["attempts"] for r in rows for p in r["panels"] if p["arm"]==a) for a in counts}},"rows":rows,
            "limits":["new synthetic source observations beyond prior calibration and holdout","conditional linear-span covariance; nonlinear learned-shape uncertainty not fully propagated","selection uses first calibration only; no physical or blind generalization"]}
