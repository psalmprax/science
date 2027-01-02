"""Audit-only R29 split domain-aware calibration and variable projection."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from apedp_dyn.independent_equation_audit import (
    DRAWS,
    HIGH,
    LOW,
    PANEL_ROWS,
    AuditConfig,
    Expression,
    ExpressionNode,
    digest,
    load_cases,
    load_config,
    noise_scale,
    seed,
)
from apedp_dyn.independent_parameter_audit import (
    CAL_ROWS,
    FrozenShape,
    _clean,
    _decimal_nodes,
    evaluate_holdout,
    fit_linear,
    state,
)

TAG="apedp-r29-domain-aware-calibration-v1"
MAX_NFEV=120


def rng_for(key: str, tag: str) -> np.random.Generator:
    return np.random.default_rng(seed(TAG,key,tag))


def _non_global_shape_tokens(node: ExpressionNode, found: dict[str,float]) -> None:
    # Strip literal outer scales only. Other occurrences of the same token
    # inside shape remain tied and optimizable. No function/term is added.
    if node[0]=="number":
        return
    if node[0]=="binary" and node[1] is ast.Mult:
        if node[2][0]=="number":
            _non_global_shape_tokens(node[3],found)
            return
        if node[3][0]=="number":
            _non_global_shape_tokens(node[2],found)
            return
    if node[0]=="binary" and node[1] is ast.Div and node[3][0]=="number":
        _non_global_shape_tokens(node[2],found)
        return
    if node[0]=="unary":
        _non_global_shape_tokens(node[2],found)
        return
    _decimal_nodes(node,found)


def variable_project(shape: FrozenShape,x: np.ndarray,y: np.ndarray,sigma: float) -> tuple[dict[str,float],dict[str,Any]]:
    """Eliminate nuisance amplitudes on shape split only, then freeze shape."""
    found: dict[str,float]={}
    for _,term in shape.terms:
        _non_global_shape_tokens(term,found)
    keys=list(found)
    original=np.array(list(found.values()),dtype=float)
    scale=np.maximum(np.abs(original),.1)
    def params(q:np.ndarray) -> dict[str,float]:
        return {**shape.params,**{k:float(v) for k,v in zip(keys,original+scale*q,strict=True)}}
    def residual(q:np.ndarray)->np.ndarray:
        b=shape.design(x,params(q))
        try:
            fit=fit_linear(b,y,sigma)
            r=(b@fit.coef-y)/sigma
            value = np.asarray(np.where(np.isfinite(r),np.clip(r,-1e8,1e8),1e8))
            if not isinstance(value, np.ndarray):
                raise TypeError("expected a NumPy array result")
            return value
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            return np.full(len(y),1e8)
    q0=np.zeros(len(keys))
    r0=residual(q0)
    if not np.all(np.abs(r0)<1e8):
        raise ValueError("invalid starting variable-projection shape")
    if not keys:
        return shape.params,{"status":"NO_NON_GLOBAL_PARAMETERS","parameters":0,"nfev":0}
    result=least_squares(residual,q0,bounds=(-10,10),max_nfev=MAX_NFEV)
    if not result.success:
        raise ValueError("variable-projection optimizer did not converge within budget")
    r1=residual(result.x)
    if not np.all(np.abs(r1)<1e8) or np.linalg.norm(r1)>np.linalg.norm(r0)*(1+1e-10):
        raise ValueError("invalid or worsening variable projection")
    return params(result.x),{"status":"VARIABLE_PROJECTED_SHAPE","parameters":len(keys),"nfev":int(result.nfev),"sse_before":float(r0@r0),"sse_after":float(r1@r1),"bound_hits":int(np.count_nonzero(np.abs(result.x)>=9.9999))}


def calibration(truth:Expression,key:str,inputs:int,sigma:float,tag:str,cfg:AuditConfig,broad:bool) -> tuple[np.ndarray,np.ndarray,dict[str,int]]:
    rng=rng_for(key,tag)
    n_inside=CAL_ROWS//2 if broad else CAL_ROWS
    x=rng.uniform(LOW,HIGH,(n_inside,inputs))
    clean=_clean(truth,x)
    if not np.isfinite(clean).all():
        raise ValueError("nonfinite inside calibration truth")
    receipt={"inside":n_inside,"wider":0,"wider_attempted":0,"wider_refused":0}
    if broad:
        cap=cfg.cap*np.max(np.abs(clean))
        selected: list[np.ndarray]=[]
        vals=[]
        need=CAL_ROWS-n_inside
        while len(selected)<need:
            probe=rng.uniform(max(LOW/2,LOW-cfg.widen*(HIGH-LOW)),HIGH+cfg.widen*(HIGH-LOW),(need-len(selected),inputs))
            value=_clean(truth,probe)
            keep=np.isfinite(value)&(np.abs(value)<=cap)
            receipt["wider_attempted"]+=len(probe)
            receipt["wider_refused"]+=int(np.count_nonzero(~keep))
            selected.extend(probe[keep])
            vals.extend(value[keep])
            if receipt["wider_attempted"]>8*need:
                raise ValueError("insufficient eligible wider calibration rows")
        x=np.concatenate([x,np.asarray(selected)],axis=0)
        clean=np.concatenate([clean,np.asarray(vals)])
        receipt["wider"]=len(selected)
    return x,clean+sigma*rng.standard_normal(len(clean)),receipt


def calibrate_candidate(formula:str,inputs:int,inside_amp:tuple[np.ndarray,np.ndarray],wide_shape:tuple[np.ndarray,np.ndarray],wide_amp:tuple[np.ndarray,np.ndarray],sigma:float)->tuple[FrozenShape,dict[str,Any]]:
    """Fit interface has no holdout, ground truth, candidate outcome labels."""
    shape=FrozenShape(formula,inputs)
    arms={}
    for name in ("inside_linear","wide_linear","wide_variable_projection"):
        try:
            meta={"status":"FROZEN_ORIGINAL_SHAPE","parameters":0,"nfev":0}
            p=shape.params
            if name=="wide_variable_projection":
                p,meta=variable_project(shape,*wide_shape,sigma)
            x,y=inside_amp if name=="inside_linear" else wide_amp
            f=fit_linear(shape.design(x,p),y,sigma)
            arms[name]={"fit":f,"params":p,"shape":meta,"amplitudes":len(f.coef),"condition":f.condition,"calibration_amplitude_sse":f.calibration_sse}
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            arms[name]={"refusal":str(exc)}
    return shape,arms


def audit_case(case:dict[str,Any],cfg:AuditConfig,alpha:float,fixed_alpha:float)->dict[str,Any]:
    truth=Expression(case["truth"],case["inputs"])
    key=case["problem_key"]
    sigma=noise_scale(case,truth)
    xi,yi,mi=calibration(truth,key,case["inputs"],sigma,"inside-amplitude",cfg,False)
    xs,ys,ms=calibration(truth,key,case["inputs"],sigma,"wide-shape",cfg,True)
    xa,ya,ma=calibration(truth,key,case["inputs"],sigma,"wide-amplitude",cfg,True)
    try:
        shape,arms=calibrate_candidate(case["law"],case["inputs"],(xi,yi),(xs,ys),(xa,ya),sigma)
    except ValueError as exc:
        return {**case,"status":"REFUSED","reason":str(exc),"panels":[]}
    panels=[]
    for draw in range(DRAWS):
        inside=rng_for(key,f"inside-{draw}").uniform(LOW,HIGH,(PANEL_ROWS,case["inputs"]))
        inside_truth=_clean(truth,inside)
        cap=cfg.cap*np.max(np.abs(inside_truth[np.isfinite(inside_truth)]))
        wide=rng_for(key,f"wider-{draw}").uniform(max(LOW/2,LOW-cfg.widen*(HIGH-LOW)),HIGH+cfg.widen*(HIGH-LOW),(PANEL_ROWS,case["inputs"]))
        for domain,points,clean in (("inside",inside,inside_truth),("wider",wide,_clean(truth,wide))):
            valid=np.isfinite(clean)
            keep=valid if domain=="inside" else valid&(np.abs(clean)<=cap)
            xx,cc=points[keep],clean[keep]
            panel={"domain":domain,"draw":draw,"truth_invalid":int(np.count_nonzero(~valid)),"capped":int(np.count_nonzero(valid&~keep)),
                   "points_sha256":digest(points.tobytes()),"testable":bool(len(xx)>=cfg.minimum and (domain!="inside" or valid.all()))}
            if panel["testable"]:
                y=cc+sigma*rng_for(key,f"noise-{domain}-{draw}").standard_normal(len(cc))
                panel.update(evaluate_holdout(shape,arms,xx,y,cc,sigma,alpha,fixed_alpha,cfg))
            panels.append(panel)
    fits={k:({**{kk:vv for kk,vv in arm.items() if kk!="fit"},"amplitude_coefficients":arm["fit"].coef.tolist()} if "fit" in arm else arm) for k,arm in arms.items()}
    return {**case,"status":"AUDITED","known_sigma":sigma,"fits":fits,"calibrations":{"inside_amplitude":{**mi,"sha256":digest(xi.tobytes()+yi.tobytes())},"wide_shape":{**ms,"sha256":digest(xs.tobytes()+ys.tobytes())},"wide_amplitude":{**ma,"sha256":digest(xa.tobytes()+ya.tobytes())}},"panels":panels}


def summarize(rows:list[dict[str,Any]])->dict[str,Any]:
    arms=("inside_linear","wide_linear","wide_variable_projection")
    tables={}
    for arm,score in [("original","fixed")]+[(a,s) for a in arms for s in ("naive","covariance")]:
        counts=Counter((r["recorded_counted"],state(r,arm,score)) for r in rows)
        tables[arm+"/"+score]=[{"old_label":k,"new_status":v,"count":n} for (k,v),n in sorted(counts.items())]
    diagnostics={}
    for arm in arms:
        count: Counter[tuple[str, str]]=Counter()
        for r in rows:
            pp=[p["arms"][arm] for p in r["panels"] if p.get("testable")]
            if len(pp)!=4 or any(p["status"]!="TESTED" for p in pp):
                outcome="REFUSED"
            else:
                outcome="ALL_4_ACCURATE" if all(p["clean_accurate"] for p in pp) else "R2_FAILURE"
            count[r["recorded_counted"],outcome]+=1
        diagnostics[arm]=[{"old_label":k,"clean_accuracy":v,"count":n} for (k,v),n in sorted(count.items())]
    panels=[p for r in rows for p in r["panels"] if p.get("testable")]
    return {"reports":len(rows),"panels_testable":len(panels),"truth_control_failures":sum(p["truth_control_rejected"] for p in panels),"offset_control_rejections":sum(p["offset_control_rejected"] for p in panels),"by_old_label":tables,"clean_accuracy":diagnostics,
            "wider_calibration_requested":sum(r.get("calibrations",{}).get(k,{}).get("wider_attempted",0) for r in rows for k in ("wide_shape","wide_amplitude")),"wider_calibration_refused":sum(r.get("calibrations",{}).get(k,{}).get("wider_refused",0) for r in rows for k in ("wide_shape","wide_amplitude")),
            "variable_refusals":dict(Counter(r.get("fits",{}).get("wide_variable_projection",{}).get("refusal",r.get("reason")) for r in rows if "refusal" in r.get("fits",{}).get("wide_variable_projection",{}) or "reason" in r))}


def run(root:Path)->dict[str,Any]:
    cfg=load_config(root)
    cases,coverage=load_cases(root)
    panels=len(cases)*2*DRAWS
    alpha=(1-cfg.confidence)/(panels*8)
    fixed_alpha=(1-cfg.confidence)/(panels*2)
    rows=[audit_case(c,cfg,alpha,fixed_alpha) for c in cases]
    return {"status":"AUDIT_ONLY_DISCLOSED_SYNTHETIC_WIDER_CALIBRATION","base_stage":"ca6efcc7a4d512dd809dbf04da2e00229a416de4","coverage":coverage,
            "plan":{"seed_tag":TAG,"calibration_rows_per_split":CAL_ROWS,"shape_max_nfev":MAX_NFEV,"nominal_inside_per_wide_split":CAL_ROWS//2,"nominal_wider_per_wide_split":CAL_ROWS//2,"heldout_draws_per_domain":DRAWS,"heldout_rows_per_panel":PANEL_ROWS,"alpha_per_test":alpha,"old_fixed_alpha":fixed_alpha},"summary":summarize(rows),"rows":rows,
            "limits":["new wider measurements required; not free or present in original data","conditional exact linear covariance only, nonlinear uncertainty not complete","new calibrated model not original coefficient admission","disclosed synthetic laws; no universal or physical conclusion"]}
