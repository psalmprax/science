"""Audit-only split parameter learning and exact conditional linear uncertainty.

The nonlinear shape is learned on one draw and frozen. Independent amplitude
calibration has exact Gaussian prediction covariance conditional on that shape
and the two design matrices. This does not certify nonlinear shape uncertainty
or the original fixed coefficients. No truth label enters fitting or scoring.
"""
from __future__ import annotations

import ast
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass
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
    clean_number,
    digest,
    gaussian_cutoff,
    load_cases,
    load_config,
    noise_scale,
    seed,
)

BASE_STAGE="ca6efcc7a4d512dd809dbf04da2e00229a416de4"
TAG="apedp-r28-independent-parameter-v1"
CAL_ROWS=2048
MAX_TERMS=32
MAX_DECIMALS=32
MAX_NFEV=60
CONDITION_MAX=1e10
R27_COMPRESSED="benchmarks/independent_equation_audit/R27_H4_independent_receipt.json.gz"
R27_COMPRESSED_SHA="06318a44d107a328479c74073c2e30a93dfd87e75210af9293a01f5bf58320de"
R27_RAW_SHA="12ca03f21c6369cdc95ad612391923b62f1f7be8c92363170aab8caf35ea1364"
FUNCS={"sin":np.sin,"cos":np.cos,"exp":np.exp,"log":np.log,"sqrt":np.sqrt,"tanh":np.tanh}
OPS={ast.Add:np.add,ast.Sub:np.subtract,ast.Mult:np.multiply,ast.Div:np.divide,ast.Pow:np.power}


def _decimal_nodes(node: ExpressionNode, found: dict[str,float], exponent: bool=False) -> None:
    if node[0]=="number":
        token=node[1]
        if not exponent and ("." in token or "e" in token.lower()):
            found.setdefault(token,node[2])
    elif node[0]=="binary":
        _decimal_nodes(node[2],found,exponent)
        _decimal_nodes(node[3],found,exponent or node[1] is ast.Pow)
    elif node[0] == "call" or node[0] == "unary":
        _decimal_nodes(node[2],found,exponent)


def _terms(node: ExpressionNode, sign: int=1) -> list[tuple[int, ExpressionNode]]:
    if node[0]=="binary" and node[1] in (ast.Add, ast.Sub):
        return _terms(node[2],sign)+_terms(node[3],sign if node[1] is ast.Add else -sign)
    if node[0]=="unary":
        return _terms(node[2],-sign if node[1] is ast.USub else sign)
    return [(sign,node)]


def _vec(node: ExpressionNode, x: np.ndarray, params: dict[str,float], exponent: bool=False) -> np.ndarray:
    if node[0]=="number":
        return np.full(len(x),node[2] if exponent else params.get(node[1],node[2]))
    if node[0]=="input":
        return x[:,node[1]]
    if node[0]=="binary":
        out=OPS[node[1]](_vec(node[2],x,params,exponent),_vec(node[3],x,params,exponent or node[1] is ast.Pow))
    elif node[0]=="unary":
        out=_vec(node[2],x,params,exponent)
        if node[1] is ast.USub:
            out=-out
    else:
        out=FUNCS[node[1]](_vec(node[2],x,params,exponent))
    value = np.asarray(np.where(np.isfinite(out),out,np.nan))
    if not isinstance(value, np.ndarray):
        raise TypeError("expected a NumPy array result")
    return value


class FrozenShape:
    """Existing syntax only; repeated non-exponent decimal tokens tied."""

    def __init__(self, formula: str, inputs: int):
        self.expression=Expression(formula,inputs)
        self.inputs=inputs
        self.params: dict[str,float]={}
        _decimal_nodes(self.expression.root,self.params)
        self.terms=_terms(self.expression.root)
        if len(self.params)>MAX_DECIMALS or not 1<=len(self.terms)<=MAX_TERMS:
            raise ValueError("shape size bound")

    def evaluate(self, x: np.ndarray, p: dict[str,float]) -> np.ndarray:
        with np.errstate(all="ignore"):
            return _vec(self.expression.root,x,p)

    def design(self, x: np.ndarray, p: dict[str,float]) -> np.ndarray:
        with np.errstate(all="ignore"):
            value = np.asarray(np.column_stack([sign*_vec(t,x,p) for sign,t in self.terms]))
            if not isinstance(value, np.ndarray):
                raise TypeError("expected a NumPy array result")
            return value

    def learn(self, x: np.ndarray, y: np.ndarray, sigma: float) -> tuple[dict[str,float],dict[str,Any]]:
        """Bounded decimal refit on the first calibration only."""
        original=np.array(list(self.params.values()),dtype=float)
        keys=list(self.params)
        def actual(q: np.ndarray) -> dict[str,float]:
            return {k:float(v) for k,v in zip(keys,original+scale*q,strict=True)}
        scale=np.maximum(np.abs(original),0.1)
        def residual(q: np.ndarray) -> np.ndarray:
            pred=self.evaluate(x,actual(q))
            with np.errstate(all="ignore"):
                r=(pred-y)/sigma
            # Invalid candidate trial is not silently discarded or accepted.
            value = np.asarray(np.where(np.isfinite(r),np.clip(r,-1e8,1e8),1e8))
            if not isinstance(value, np.ndarray):
                raise TypeError("expected a NumPy array result")
            return value
        if len(keys)==0:
            return self.params,{"status":"FROZEN_NO_DECIMALS","parameters":0,"nfev":0}
        r0=residual(np.zeros(len(keys)))
        if not np.all(np.abs(r0)<1e8):
            raise ValueError("invalid starting shape")
        result=least_squares(residual,np.zeros(len(keys)),bounds=(-10,10),max_nfev=MAX_NFEV)
        if not result.success:
            # Preserve a finite nonconvergent candidate only as explicit refusal.
            raise ValueError("shape optimizer did not converge within budget")
        p=actual(result.x)
        r1=residual(result.x)
        if not np.all(np.abs(r1)<1e8) or np.linalg.norm(r1)>np.linalg.norm(r0)*(1+1e-10):
            raise ValueError("invalid or worsening shape fit")
        return p,{"status":"SHAPE_CALIBRATED","parameters":len(keys),"nfev":int(result.nfev),"njev":None if result.njev is None else int(result.njev),
                  "calibration_sse_before":float(r0@r0),"calibration_sse_after":float(r1@r1),
                  "max_normalized_change":float(np.max(np.abs(result.x))),"bound_hits":int(np.count_nonzero(np.abs(result.x)>=9.9999))}


@dataclass(frozen=True)
class LinearFit:
    coef: np.ndarray
    scales: np.ndarray
    sv: np.ndarray
    vt: np.ndarray
    condition: float
    calibration_sse: float


def fit_linear(a: np.ndarray, y: np.ndarray, sigma: float) -> LinearFit:
    """Full-rank known-noise amplitude fit on independent calibration rows."""
    a=np.asarray(a,dtype=float)
    y=np.asarray(y,dtype=float)
    if a.ndim!=2 or len(a)!=len(y) or y.ndim!=1 or not 1<=a.shape[1]<=MAX_TERMS or len(a)<=a.shape[1] or not np.isfinite(a).all() or not np.isfinite(y).all() or not math.isfinite(sigma) or sigma<=0:
        raise ValueError("invalid amplitude design or data")
    scales=np.linalg.norm(a,axis=0)
    if not np.isfinite(scales).all() or np.any(scales<=0):
        raise ValueError("zero/nonfinite column scale")
    u,s,vt=np.linalg.svd(a/scales,full_matrices=False)
    if s[-1]<=s[0]/CONDITION_MAX:
        raise ValueError("rank-deficient or ill-conditioned amplitude design")
    coef=(vt.T@((u.T@y)/s))/scales
    residual=(y-a@coef)/sigma
    if not np.isfinite(coef).all() or not np.isfinite(residual).all():
        raise ValueError("nonfinite amplitude fit")
    return LinearFit(coef,scales,s,vt,float(s[0]/s[-1]),float(residual@residual))


def covariance_score(b: np.ndarray, y: np.ndarray, fit: LinearFit, sigma: float) -> dict[str,Any]:
    """Thin-SVD score for e ~ N(0, sigma²(I + C Cᵀ)), conditionally.

    Project onto left singular directions of C and scale their whitened
    coordinates, plus retain the orthogonal residual. Avoid subtracting two
    large quadratic forms or materializing an N-by-N covariance matrix.
    """
    b=np.asarray(b,dtype=float)
    y=np.asarray(y,dtype=float)
    if b.ndim!=2 or b.shape[1]!=len(fit.coef) or y.shape!=(len(b),) or not np.isfinite(b).all() or not np.isfinite(y).all() or not math.isfinite(sigma) or sigma<=0:
        raise ValueError("invalid held-out design")
    pred=b@fit.coef
    z=(y-pred)/sigma
    c=((b/fit.scales)@fit.vt.T)/fit.sv
    if not np.isfinite(c).all() or not np.isfinite(z).all():
        raise ValueError("nonfinite held-out uncertainty")
    u,d,_=np.linalg.svd(c,full_matrices=False)
    projected=u.T@z
    residual=z-u@projected
    # hypot avoids overflow of 1+d² for large extrapolation uncertainties.
    score=float(residual@residual+np.sum((projected/np.hypot(1,d))**2))
    naive=float(z@z)
    factors=np.hypot(1,np.linalg.norm(c,axis=1))
    if not np.isfinite([score,naive]).all() or not np.isfinite(factors).all():
        raise ValueError("nonfinite predictive score")
    return {"score":score,"naive_score":naive,"predictions":pred,"p95_sigma_inflation":float(np.quantile(factors,.95)),"max_sigma_inflation":float(np.max(factors))}


def fixed_score(pred: np.ndarray, y: np.ndarray, sigma: float) -> float:
    if pred.shape!=y.shape or not np.isfinite(pred).all():
        return math.inf
    with np.errstate(all="ignore"):
        z=(pred-y)/sigma
        return float(z@z)


def clean_r2(pred: np.ndarray, clean: np.ndarray) -> float|None:
    score=fixed_score(pred,clean,1.0)
    spread=float(np.sum((clean-clean.mean())**2))
    if not math.isfinite(score) or not math.isfinite(spread) or spread<=0:
        return None
    return clean_number(1-score/spread)


def rng_for(problem_key: str, draw: str) -> np.random.Generator:
    return np.random.default_rng(seed(TAG,problem_key,draw))


def _clean(truth: Expression, x: np.ndarray) -> np.ndarray:
    value = np.asarray(np.fromiter((truth(tuple(map(float,row))) for row in x),float,count=len(x)))
    if not isinstance(value, np.ndarray):
        raise TypeError("expected a NumPy array result")
    return value


def new_calibration(truth: Expression, key: str, inputs: int, sigma: float, tag: str) -> tuple[np.ndarray,np.ndarray]:
    rng=rng_for(key,tag)
    x=rng.uniform(LOW,HIGH,(CAL_ROWS,inputs))
    y=_clean(truth,x)+sigma*rng.standard_normal(CAL_ROWS)
    if not np.isfinite(y).all():
        raise ValueError("nonfinite calibration truth")
    return x,y


def calibrate_candidate(formula: str, inputs: int, x_shape: np.ndarray, y_shape: np.ndarray,
                        x_amp: np.ndarray, y_amp: np.ndarray, sigma: float) -> tuple[FrozenShape,dict[str,Any]]:
    """Public fit interface deliberately has no receipt label or truth oracle."""
    shape=FrozenShape(formula,inputs)
    arms={}
    for tag in ("linear_original_shape","shape_then_linear"):
        try:
            params,meta=(shape.params,{"status":"FROZEN_ORIGINAL_SHAPE","parameters":len(shape.params),"nfev":0}) if tag=="linear_original_shape" else shape.learn(x_shape,y_shape,sigma)
            fit=fit_linear(shape.design(x_amp,params),y_amp,sigma)
            arms[tag]={"fit":fit,"params":params,"shape":meta,"amplitudes":len(fit.coef),"condition":fit.condition,
                       "calibration_amplitude_sse":fit.calibration_sse}
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            arms[tag]={"refusal":str(exc)}
    return shape,arms


def evaluate_holdout(candidate: FrozenShape, arms: dict[str,Any], x: np.ndarray,y: np.ndarray, clean: np.ndarray,
                     sigma: float, alpha: float, fixed_alpha: float, cfg: AuditConfig) -> dict[str,Any]:
    cutoff=gaussian_cutoff(len(x),alpha)
    original_cutoff=gaussian_cutoff(len(x),fixed_alpha)
    original=candidate.evaluate(x,candidate.params)
    baseline=fixed_score(original,y,sigma)
    arm_results: dict[str, dict[str, Any]] = {}
    out: dict[str, Any]={"eligible":len(x),"cutoff":cutoff,"original_cutoff":original_cutoff,"original_score":clean_number(baseline),
         "original_rejected":bool(not math.isfinite(baseline) or baseline>original_cutoff),"original_clean_r2":clean_r2(original,clean),
         "truth_control_rejected":bool(fixed_score(clean,y,sigma)>cutoff),"offset_control_rejected":bool(fixed_score(clean+8*sigma,y,sigma)>cutoff),"arms":arm_results}
    for k,item in arms.items():
        if "refusal" in item:
            arm_results[k]={"status":"REFUSED","reason":item["refusal"]}
            continue
        try:
            value=covariance_score(candidate.design(x,item["params"]),y,item["fit"],sigma)
            predicted=value.pop("predictions")
            r2=clean_r2(predicted,clean)
            arm_results[k]={"status":"TESTED",**value,"covariance_rejected":bool(value["score"]>cutoff),
                            "naive_rejected":bool(value["naive_score"]>cutoff),"clean_r2":r2,
                            "clean_accurate":r2 is not None and r2>=cfg.accuracy}
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            arm_results[k]={"status":"REFUSED","reason":str(exc)}
    return out


def audit_case(case: dict[str,Any],cfg: AuditConfig,alpha: float,fixed_alpha: float) -> dict[str,Any]:
    truth=Expression(case["truth"],case["inputs"])
    key=case["problem_key"]
    sigma=noise_scale(case,truth)
    x_shape,y_shape=new_calibration(truth,key,case["inputs"],sigma,"shape")
    x_amp,y_amp=new_calibration(truth,key,case["inputs"],sigma,"amplitude")
    try:
        candidate,arms=calibrate_candidate(case["law"],case["inputs"],x_shape,y_shape,x_amp,y_amp,sigma)
    except ValueError as exc:
        return {**case,"status":"REFUSED","reason":str(exc),"panels":[]}
    panels=[]
    for draw in range(DRAWS):
        # Distinct key-derived random streams; cap conditional on inside panel.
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
                panel.update(evaluate_holdout(candidate,arms,xx,y,cc,sigma,alpha,fixed_alpha,cfg))
            panels.append(panel)
    fit_records={k:({**{kk:vv for kk,vv in arm.items() if kk!="fit"},"amplitude_coefficients":arm["fit"].coef.tolist()} if "fit" in arm else arm) for k,arm in arms.items()}
    return {**case,"known_sigma":sigma,"status":"AUDITED","calibrations":{"shape_sha":digest(x_shape.tobytes()+y_shape.tobytes()),"amplitude_sha":digest(x_amp.tobytes()+y_amp.tobytes())},
            "fits":fit_records,"panels":panels}


def state(row: dict[str,Any],arm: str,score: str) -> str:
    panels=row.get("panels",[])
    if len(panels)!=2*DRAWS or any(not p.get("testable",False) for p in panels):
        return "REFUSED"
    if arm=="original":
        return "REJECTED" if any(p["original_rejected"] for p in panels) else "NOT_REJECTED"
    arms=[p["arms"][arm] for p in panels]
    if any(p["status"]!="TESTED" for p in arms):
        return "REFUSED"
    return "REJECTED" if any(p[score+"_rejected"] for p in arms) else "NOT_REJECTED"


def summary(rows: list[dict[str,Any]], old: dict[str,Any]) -> dict[str,Any]:
    tables={}
    for arm,score in (("original","fixed"),("linear_original_shape","naive"),("linear_original_shape","covariance"),("shape_then_linear","naive"),("shape_then_linear","covariance")):
        counts=Counter((r["recorded_counted"],state(r,arm,score)) for r in rows)
        tables[arm+"/"+score]=[{"old_label":k,"new_status":v,"count":n} for (k,v),n in sorted(counts.items())]
    diagnostics={}
    for arm in ("linear_original_shape","shape_then_linear"):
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
    old_fail={r["problem_key"] for r in old["rows"] if any(p.get("fixed_candidate_rejected",False) for p in r["panels"])}
    transitions={}
    for arm in ("linear_original_shape","shape_then_linear"):
        q=Counter((r["recorded_counted"],state(r,arm,"covariance")) for r in rows if r["problem_key"] in old_fail)
        transitions[arm]=[{"old_label":k,"new_status":v,"count":n} for (k,v),n in sorted(q.items())]
    return {"reports":len(rows),"panels_testable":len(panels),"truth_control_failures":sum(p["truth_control_rejected"] for p in panels),
            "offset_control_rejections":sum(p["offset_control_rejected"] for p in panels),"by_old_label":tables,"clean_accuracy":diagnostics,
            "r27_fixed_rejections_recalibrated":transitions,
            "shape_refusal_reasons":dict(Counter(r.get("fits",{}).get("shape_then_linear",{}).get("refusal",r.get("reason")) for r in rows if "refusal" in r.get("fits",{}).get("shape_then_linear",{}) or "reason" in r))}


def old_receipt(root: Path) -> dict[str,Any]:
    payload=(root/R27_COMPRESSED).read_bytes()
    if digest(payload)!=R27_COMPRESSED_SHA:
        raise ValueError("R27 compressed receipt digest mismatch")
    raw=gzip.decompress(payload)
    if digest(raw)!=R27_RAW_SHA:
        raise ValueError("R27 raw receipt digest mismatch")
    decoded = json.loads(raw)
    if not isinstance(decoded, dict):
        raise ValueError("R27 receipt must be an object")
    return decoded


def run(root: Path) -> dict[str,Any]:
    cfg=load_config(root)
    cases,coverage=load_cases(root)
    old=old_receipt(root)
    panels=len(cases)*2*DRAWS
    alpha=(1-cfg.confidence)/(panels*6)
    fixed_alpha=(1-cfg.confidence)/(panels*2)
    rows=[audit_case(c,cfg,alpha,fixed_alpha) for c in cases]
    return {"status":"AUDIT_ONLY_DISCLOSED_SYNTHETIC_PARAMETER_CALIBRATION","base_stage":BASE_STAGE,"r27_raw_sha256":R27_RAW_SHA,
            "coverage":coverage,"plan":{"seed_tag":TAG,"calibration_rows_per_split":CAL_ROWS,"max_decimals":MAX_DECIMALS,"max_terms":MAX_TERMS,"max_nfev":MAX_NFEV,"condition_max":CONDITION_MAX,"heldout_rows_per_panel":PANEL_ROWS,"heldout_draws_per_domain":DRAWS,"alpha_per_test":alpha,"old_fixed_alpha":fixed_alpha},
            "summary":summary(rows,old),"rows":rows,
            "limits":["new numerical calibration model, not admission of original coefficients","Gaussian covariance exact only conditional on the frozen learned linear span and full rank","nonlinear shape uncertainty not fully propagated","top-level amplitude span may relax implicit ties","synthetic disclosed structures and finite heldout sample only"]}
