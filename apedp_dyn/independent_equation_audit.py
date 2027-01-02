"""Audit-only independent scalar law interpreter and finite-panel falsification.

No imports from the proposer, discovery engine, SymPy, or original referee.
Only the existing, disclosed R18 receipts are consumed. High-precision check
uses mpmath as a separate scalar backend; its numerical comparison is not an
interval certificate. Statistical bounds condition on known synthetic noise
and fixed predictions, not fitted-parameter uncertainty.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import random
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import mpmath as mp
import numpy as np
from scipy.stats import beta

BASE_STAGE = "3725660f156f1c06d4d29628fa3c2a86e19ab4c1"
PANEL_ROWS = 1024
DRAWS = 2
LOW, HIGH = 1.0, 5.0
SEED_TAG = "apedp-r27-independent-h4-v1"
ARCHIVE = "docs/evidence/checkpoints/APEDP-R18-flagship-development-evidence.zip"
MEMBER = "multi-confirm-first.json"
MEMBER_SHA = "839e91ef27938317e0cbb77f9bdce78e27de8b723a1f6e9c741b8233cdb34427"
PINS = {
    ARCHIVE: "3f79a1f585444e0954ab21ac69dcf154b0d829dc69f550101e8143d19a13db1f",
    "benchmarks/wrong_reports/round3.json": "82052d04e9b06cb57da488cd37a5867ce20ff9ecc13852e5bd82bf13dec230fe",
    "benchmarks/wrong_reports/traps3.json": "58e570b29679692f87741fa1eca7dba98c387df38ed0296545b4950a9e0107ef",
    "specifications/discovery_checks_v1.json": "60eabf58a23c9f2d366d45875e427999bb34c4086cb74107caf9dabd7bb220d0",
    "specifications/discovery_checks_additions_v1.json": "d6df5247fbc415bd9e30ad694b70e4c798dab63bde00cde604740da237bc7a50",
}
ExpressionNode: TypeAlias = (
    tuple[Literal["number"], str, float]
    | tuple[Literal["input"], int]
    | tuple[Literal["binary"], type[ast.operator], "ExpressionNode", "ExpressionNode"]
    | tuple[Literal["unary"], type[ast.unaryop], "ExpressionNode"]
    | tuple[Literal["call"], str, "ExpressionNode"]
)

FUNCTIONS = {"sin", "cos", "exp", "log", "sqrt", "tanh"}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def pinned_read(root: Path, name: str) -> bytes:
    raw = (root / name).read_bytes()
    if digest(raw) != PINS[name]:
        raise ValueError(f"source digest mismatch: {name}")
    return raw


def seed(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("|".join(parts).encode()).digest()[:8], "big")


def clean_number(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


class Expression:
    """Closed AST grammar, interpreted without eval or generated code."""

    def __init__(self, expression: str, inputs: int):
        if type(inputs) is not int or not 1 <= inputs <= 12 or not isinstance(expression, str) or len(expression) > 16000:
            raise ValueError("bad expression interface")
        self.inputs = inputs
        try:
            tree = ast.parse(expression, mode="eval")
        except (SyntaxError, RecursionError) as exc:
            raise ValueError("invalid expression syntax") from exc
        if sum(1 for _ in ast.walk(tree)) > 2000:
            raise ValueError("expression node bound")
        self.root = self._convert(tree.body, expression, 0)

    def _convert(self, node: ast.AST, expression: str, depth: int) -> ExpressionNode:
        if depth > 64:
            raise ValueError("expression depth bound")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and isinstance(node.value, (int, float)):
            token = ast.get_source_segment(expression, node)
            if token is None or not math.isfinite(float(node.value)):
                raise ValueError("nonfinite constant")
            return ("number", token, float(node.value))
        if isinstance(node, ast.Name) and node.id in {f"x{i}" for i in range(self.inputs)}:
            return ("input", int(node.id[1:]))
        if isinstance(node, ast.BinOp) and (type(node.op) in BINARY or isinstance(node.op, ast.Pow)):
            return ("binary", type(node.op), self._convert(node.left, expression, depth+1), self._convert(node.right, expression, depth+1))
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            return ("unary", type(node.op), self._convert(node.operand, expression, depth+1))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords:
            return ("call", node.func.id, self._convert(node.args[0], expression, depth+1))
        raise ValueError(f"unsupported expression node: {type(node).__name__}")

    @staticmethod
    def _scalar(tree: ExpressionNode, row: tuple[float, ...], high: bool) -> Any:
        if tree[0] == "number":
            out = mp.mpf(tree[1]) if high else tree[2]
        elif tree[0] == "input":
            out = row[tree[1]]
        elif tree[0] == "binary":
            a = Expression._scalar(tree[2], row, high)
            b = Expression._scalar(tree[3], row, high)
            if tree[1] is ast.Pow:
                out = mp.power(a,b) if high else math.pow(a,b)
            else:
                out = BINARY[tree[1]](a,b)
        elif tree[0] == "unary":
            val = Expression._scalar(tree[2], row, high)
            out = -val if tree[1] is ast.USub else +val
        else:
            val = Expression._scalar(tree[2], row, high)
            out = getattr(mp if high else math, tree[1])(val)
        if high:
            if not mp.isfinite(out) or mp.im(out) != 0:
                raise ArithmeticError("nonreal or nonfinite intermediate")
            return mp.re(out)
        if not math.isfinite(out):
            raise ArithmeticError("nonfinite intermediate")
        return out

    def __call__(self, row: tuple[float, ...]) -> float:
        if len(row) != self.inputs or any(not math.isfinite(v) for v in row):
            return math.nan
        try:
            return float(self._scalar(self.root, row, False))
        except (ArithmeticError, ValueError, TypeError):
            return math.nan

    def high(self, row: tuple[float, ...]) -> float:
        if len(row) != self.inputs or any(not math.isfinite(v) for v in row):
            return math.nan
        try:
            with mp.workdps(80):
                out = self._scalar(self.root, tuple(mp.mpf(v) for v in row), True)
                return float(out)
        except (ArithmeticError, ValueError, TypeError):
            return math.nan


@dataclass(frozen=True)
class AuditConfig:
    accuracy: float
    widen: float
    cap: float
    minimum: int
    confidence: float


def load_config(root: Path) -> AuditConfig:
    checks = json.loads(pinned_read(root,"specifications/discovery_checks_v1.json"))["thresholds"]
    additions = json.loads(pinned_read(root,"specifications/discovery_checks_additions_v1.json"))["thresholds"]
    return AuditConfig(float(checks["DISCOVERY_ACCURACY_R2"]["value"]), float(additions["WIDER_ROWS_WIDEN"]["value"]), float(additions["WIDER_ROWS_CAP"]["value"]), int(additions["WIDER_ROWS_MIN"]["value"]), float(checks["REPORTED_WRONG_SHARE_BOUND_CONFIDENCE"]["value"]))


def load_cases(root: Path) -> tuple[list[dict[str,Any]],dict[str,int]]:
    # Full archive pin verified before opening its exact one data member.
    raw = pinned_read(root, ARCHIVE)
    import io

    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if z.namelist().count(MEMBER) != 1:
            raise ValueError("duplicate or missing evidence member")
        member=z.read(MEMBER)
    if digest(member) != MEMBER_SHA:
        raise ValueError("receipt member digest mismatch")
    record=json.loads(member)
    cases=[]
    counts={}
    for group, expected_rows, expected_reports in (("round3",299,178),("traps3",120,69)):
        rel=f"benchmarks/wrong_reports/{group}.json"
        truth_rows=json.loads(pinned_read(root,rel))["rows"]
        truths={q["problem_key"]:q for q in truth_rows}
        if len(truths)!=len(truth_rows) or record["sources"][rel]!=PINS[rel]:
            raise ValueError("truth source keys or digest mismatch")
        rows=record["sets"][group]["rows"]
        if len(rows)!=expected_rows or len({q["problem_key"] for q in rows})!=expected_rows:
            raise ValueError("unexpected evidence coverage")
        reports=0
        for q in rows:
            pk=q["problem_key"]
            truth=truths[pk]
            report=q["variants"]["H4"]["report"]
            if report is None:
                continue
            cases.append({"group":group,"problem_key":pk,"truth":truth["truth"],"inputs":truth["inputs"],"noise":truth["noise"],"law":report["law"],"recorded_counted":report["counted"],"reference_counted":(q.get("reference") or {}).get("counted")})
            reports+=1
        if reports!=expected_reports:
            raise ValueError("unexpected admitted-report coverage")
        counts[group]=expected_rows
        counts[group+"_reports"]=reports
    return cases,counts


def noise_scale(case: dict[str,Any], truth: Expression) -> float:
    # Match the source generator's noise normalization only, not its evaluator.
    rng=np.random.default_rng(seed("rows",case["problem_key"]))
    initial=rng.uniform(LOW,HIGH,(1000,case["inputs"]))
    vals=[truth(tuple(map(float,row))) for row in initial]
    if not all(map(math.isfinite,vals)):
        raise ValueError("calibration truth nonfinite")
    sigma=float(case["noise"])*math.hypot(*vals)/math.sqrt(len(vals))
    if sigma <= 0 or not math.isfinite(sigma):
        raise ValueError("invalid known synthetic noise scale")
    return sigma


def gaussian_cutoff(n: int, alpha: float) -> float:
    """Laurent-Massart one-sided chi-square upper-tail inequality."""
    if type(n) is not int or n<1 or not 0<alpha<1:
        raise ValueError("bad confidence parameters")
    x=-math.log(alpha)
    return n+2*math.sqrt(n*x)+2*x


def exact_binomial_interval(k: int, n: int, alpha: float) -> tuple[float,float]:
    """Equal-tail, exact binomial (Clopper-Pearson) bounds."""
    if type(k) is not int or type(n) is not int or not 0<=k<=n or n<1 or not 0<alpha<1:
        raise ValueError("bad event count/confidence")
    return (0.0 if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),
            1.0 if k==n else float(beta.ppf(1-alpha/2,k+1,n-k)))


def high_crosscheck(truth: Expression, candidate: Expression, row: tuple[float,...]) -> dict[str,Any]:
    out: dict[str, Any]={"input":list(row)}
    for name,expr in (("truth",truth),("candidate",candidate)):
        direct=expr(row)
        high=expr.high(row)
        out[name]={"float":clean_number(direct),"high_precision_to_float":clean_number(high),
                   "relative_gap":clean_number(abs(direct-high)/max(1,abs(high))) if math.isfinite(direct) and math.isfinite(high) else None,
                   "finite_agrees":math.isfinite(direct)==math.isfinite(high)}
    return out


def squared_norm(vals: list[float]) -> float:
    norm=math.hypot(*vals)
    return norm*norm


def evaluate_panel(case: dict[str,Any], truth: Expression, candidate: Expression, sigma: float,
                   cfg: AuditConfig, domain: str, draw: int, *, alpha_gaussian: float, alpha_binomial: float,
                   rows: list[tuple[float,...]], cap_value: float|None=None) -> dict[str,Any]:
    eligible=[]
    truth_invalid=capped=0
    for point in rows:
        target=truth(point)
        if not math.isfinite(target):
            truth_invalid+=1
        elif cap_value is not None and abs(target)>cap_value:
            capped+=1
        else:
            eligible.append((point,target,candidate(point)))
    n=len(eligible)
    result={"domain":domain,"draw":draw,"drawn":len(rows),"eligible":n,"truth_invalid":truth_invalid,"capped":capped,
            "cap_value":cap_value,"testable":n>=cfg.minimum and (domain!="inside" or truth_invalid==0),
            "design_sha256":digest(json.dumps(rows, separators=(",",":")).encode())}
    if not result["testable"]:
        return {**result,"status":"UNTESTABLE"}
    invalid=[point for point,_,pred in eligible if not math.isfinite(pred)]
    finite=[(point,target,pred) for point,target,pred in eligible if math.isfinite(pred)]
    targets=[target for _,target,_ in eligible]
    mean=math.fsum(targets)/n
    spread=squared_norm([value-mean for value in targets])
    residual=squared_norm([pred-target for _,target,pred in finite])
    r2=1-residual/spread if not invalid and spread>0 and math.isfinite(spread) else math.nan
    violations=len(invalid)+sum(abs(pred-target)>3*sigma for _,target,pred in finite)
    rng=random.Random(seed(SEED_TAG,"noise",case["problem_key"],domain,str(draw)))
    errors=[rng.gauss(0,1) for _ in eligible]
    truth_score=squared_norm(errors)
    offset_score=squared_norm([err-8 for err in errors])
    score=(squared_norm([(target-pred)/sigma+err for (_,target,pred),err in zip(eligible,errors,strict=True)]) if not invalid else math.inf)
    cutoff=gaussian_cutoff(n,alpha_gaussian)
    witnesses=[]
    if finite:
        point,_,_=max(finite,key=lambda q: abs(q[2]-q[1]))
        witnesses.append(high_crosscheck(truth,candidate,point))
    if invalid:
        witnesses.append(high_crosscheck(truth,candidate,invalid[0]))
    return {**result,"status":"EVALUATED","candidate_invalid":len(invalid),"r2":clean_number(r2),
            "clean_accurate":bool(math.isfinite(r2) and r2>=cfg.accuracy),"violations_gt_3sigma_or_invalid":violations,
            "violation_fraction":violations/n,"violation_probability_interval":list(exact_binomial_interval(violations,n,alpha_binomial)),
            "candidate_gaussian_score":clean_number(score),"truth_control_gaussian_score":truth_score,"offset_control_gaussian_score":offset_score,
            "gaussian_cutoff":cutoff,"fixed_candidate_rejected":bool(not math.isfinite(score) or score>cutoff),
            "truth_control_rejected":truth_score>cutoff,"offset_control_rejected":offset_score>cutoff,
            "high_precision_witnesses":witnesses}


def points(problem_key: str, inputs: int, domain: str, draw: int, low: float, high: float) -> list[tuple[float,...]]:
    rng=random.Random(seed(SEED_TAG,"points",problem_key,domain,str(draw)))
    return [tuple(rng.uniform(low,high) for _ in range(inputs)) for _ in range(PANEL_ROWS)]


def audit_case(case: dict[str,Any], cfg: AuditConfig, *, alpha_gaussian: float, alpha_binomial: float) -> dict[str,Any]:
    truth,candidate=Expression(case["truth"],case["inputs"]),Expression(case["law"],case["inputs"])
    sigma=noise_scale(case,truth)
    panels=[]
    wide_low=max(LOW/2,LOW-cfg.widen*(HIGH-LOW))
    wide_high=HIGH+cfg.widen*(HIGH-LOW)
    for draw in range(DRAWS):
        inside=points(case["problem_key"],case["inputs"],"inside",draw,LOW,HIGH)
        wide=points(case["problem_key"],case["inputs"],"wider",draw,wide_low,wide_high)
        scale=max((abs(v) for v in map(truth,inside) if math.isfinite(v)),default=math.nan)
        if not math.isfinite(scale) or scale<=0:
            raise ValueError("inside truth has no usable cap")
        for domain, rows, cap_value in (("inside",inside,None),("wider",wide,cfg.cap*scale)):
            panels.append(evaluate_panel(case,truth,candidate,sigma,cfg,domain,draw,alpha_gaussian=alpha_gaussian,
                                         alpha_binomial=alpha_binomial,rows=rows,cap_value=cap_value))
    if any(p["testable"] and not p["clean_accurate"] for p in panels):
        status="FALSIFIED_ON_FRESH_FINITE_PANEL"
    elif all(p["testable"] for p in panels):
        status="ACCURATE_ON_FRESH_FINITE_PANELS"
    else:
        status="UNTESTABLE_ON_SOME_PANEL"
    return {**case,"known_sigma":sigma,"status":status,"panels":panels}


def summarize(rows: list[dict[str,Any]]) -> dict[str,Any]:
    panels=[p for r in rows for p in r["panels"] if p["testable"]]
    witnesses=[v for p in panels for w in p["high_precision_witnesses"] for k,v in w.items() if k!="input"]
    axes=Counter((r["group"],r["recorded_counted"],r["status"]) for r in rows)
    fixed=Counter((r["group"],r["recorded_counted"],any(p.get("fixed_candidate_rejected",False) for p in r["panels"])) for r in rows)
    return {"reports":len(rows),"classifications":[{"group":g,"old":old,"fresh":fresh,"count":v} for (g,old,fresh),v in sorted(axes.items())],
            "fixed_parameter_noise_test":[{"group":g,"old":old,"rejected":bad,"count":v} for (g,old,bad),v in sorted(fixed.items())],
            "panels_planned":len(rows)*2*DRAWS,"panels_testable":len(panels),"truth_eligible_points":sum(p["eligible"] for p in panels),
            "candidate_invalid_points":sum(p["candidate_invalid"] for p in panels),"truth_control_failures":sum(p["truth_control_rejected"] for p in panels),
            "offset_control_rejections":sum(p["offset_control_rejected"] for p in panels),"high_precision_numeric_comparisons":len(witnesses),
            "high_precision_finiteness_disagreements":sum(not w["finite_agrees"] for w in witnesses),
            "high_precision_max_relative_gap":max((w["relative_gap"] for w in witnesses if w["relative_gap"] is not None),default=None)}


def run(root: Path) -> dict[str,Any]:
    cfg=load_config(root)
    cases,coverage=load_cases(root)
    planned=len(cases)*2*DRAWS
    alpha=1-cfg.confidence
    alpha_gaussian=alpha/(planned*2)
    alpha_binomial=alpha/planned
    rows=[audit_case(c,cfg,alpha_gaussian=alpha_gaussian,alpha_binomial=alpha_binomial) for c in cases]
    return {"status":"DISCLOSED_SYNTHETIC_AUDIT_ONLY","base_stage":BASE_STAGE,"source_digests":PINS,"member_sha256":MEMBER_SHA,
            "coverage":coverage,"plan":{"seed_tag":SEED_TAG,"draws_per_domain":DRAWS,"rows_per_draw":PANEL_ROWS,"inside":[LOW,HIGH],
                "accuracy_line":cfg.accuracy,"widen":cfg.widen,"cap":cfg.cap,"minimum":cfg.minimum,"family_confidence":cfg.confidence,
                "alpha_per_candidate_and_truth_gaussian_test":alpha_gaussian,"alpha_per_binomial_interval":alpha_binomial},
            "summary":summarize(rows),"rows":rows,
            "limits":["new draws of disclosed synthetic laws, not unseen structures or physical observations","fixed coefficients; Gaussian check ignores parameter uncertainty","eligible wider samples conditional on observed cap","finite sampled panel; not a universal proof or promotion","high-precision values are numerical cross-checks, not directed interval certificates"]}
