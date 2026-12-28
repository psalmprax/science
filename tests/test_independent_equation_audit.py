"""Independent numerical verifier tests with disclosed actual R18 inputs."""
import math
from pathlib import Path

import pytest

from apedp_dyn.independent_equation_audit import (
    AuditConfig,
    Expression,
    audit_case,
    evaluate_panel,
    exact_binomial_interval,
    gaussian_cutoff,
    load_cases,
    load_config,
    points,
)

ROOT=Path(__file__).resolve().parents[1]


def test_closed_ast_and_independent_precision():
    exp=Expression("2.3*log(1.7*x1 + 1)/(sqrt(x0 + 3.7) + 2.9)",2)
    x=(1.75,3.8)
    ref=2.3*math.log(1.7*x[1]+1)/(math.sqrt(x[0]+3.7)+2.9)
    assert exp(x)==ref
    assert exp.high(x)==pytest.approx(ref,rel=1e-14)
    assert math.isnan(Expression("sqrt(x0-2)",1)((1.0,)))
    assert math.isnan(Expression("1/(x0-1)",1)((1.0,)))
    assert math.isnan(Expression("exp(x0)",1)((1000.0,)))
    for invalid in ("x1", "(1).__class__", "__import__('os')", "x0 if x0 else 0", "True", "sin(x0,x0)", "1e999"):
        with pytest.raises(ValueError):
            Expression(invalid,1)


def test_statistical_bounds_exact_endpoints():
    n,alpha=1024,0.001
    lo,hi=exact_binomial_interval(0,n,alpha)
    assert lo==0
    assert hi==pytest.approx(1-(alpha/2)**(1/n),rel=1e-12)
    lo,hi=exact_binomial_interval(n,n,alpha)
    assert hi==1
    assert lo==pytest.approx((alpha/2)**(1/n),rel=1e-12)
    middle=exact_binomial_interval(100,n,alpha)
    assert middle[0]<100/n<middle[1]
    cutoff=gaussian_cutoff(n,alpha)
    assert cutoff==pytest.approx(n+2*math.sqrt(n*-math.log(alpha))-2*math.log(alpha))
    with pytest.raises(ValueError):
        exact_binomial_interval(5,4,0.001)


def test_fixed_candidate_falsification_and_fail_closed_domain():
    cfg=AuditConfig(accuracy=0.999,widen=0.5,cap=10,minimum=200,confidence=0.95)
    case={"problem_key":"synthetic-control","inputs":1}
    xs=points(case["problem_key"],1,"inside",0,1.0,5.0)
    truth=Expression("x0**2",1)
    same=evaluate_panel(case,truth,truth,0.02,cfg,"inside",0,alpha_gaussian=1e-7,alpha_binomial=1e-5,rows=xs)
    assert same["r2"]==1.0 and same["clean_accurate"]
    assert same["candidate_gaussian_score"]==same["truth_control_gaussian_score"]
    assert not same["truth_control_rejected"] and same["offset_control_rejected"]
    wrong=evaluate_panel(case,truth,Expression("x0**2+1",1),0.02,cfg,"inside",0,alpha_gaussian=1e-7,alpha_binomial=1e-5,rows=xs)
    assert not wrong["clean_accurate"] and wrong["fixed_candidate_rejected"]
    assert wrong["violations_gt_3sigma_or_invalid"]==len(xs)
    invalid=evaluate_panel(case,truth,Expression("sqrt(x0-2)",1),0.02,cfg,"inside",0,alpha_gaussian=1e-7,alpha_binomial=1e-5,rows=xs)
    assert invalid["candidate_invalid"]>0 and invalid["r2"] is None
    assert invalid["fixed_candidate_rejected"] and not invalid["clean_accurate"]


def test_actual_receipt_coverage_and_real_entry():
    cases,coverage=load_cases(ROOT)
    assert coverage=={"round3":299,"round3_reports":178,"traps3":120,"traps3_reports":69}
    assert len(cases)==247
    cfg=load_config(ROOT)
    result=audit_case(cases[0],cfg,alpha_gaussian=0.05/(247*8),alpha_binomial=0.05/(247*4))
    assert len(result["panels"])==4
    assert result["known_sigma"]>0
    assert all(p["testable"] and p["offset_control_rejected"] and not p["truth_control_rejected"] for p in result["panels"])
    assert len({p["design_sha256"] for p in result["panels"]})==4
    assert result==audit_case(cases[0],cfg,alpha_gaussian=0.05/(247*8),alpha_binomial=0.05/(247*4))
