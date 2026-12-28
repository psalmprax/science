"""Independent checks of conditional covariance, frozen topology and real receipt entry."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from apedp_dyn.independent_equation_audit import load_cases, load_config
from apedp_dyn.independent_parameter_audit import (
    FrozenShape,
    audit_case,
    calibrate_candidate,
    covariance_score,
    fit_linear,
    old_receipt,
)

ROOT=Path(__file__).resolve().parents[1]


def test_covariance_low_rank_matches_independent_dense_control():
    rng=np.random.default_rng(42)
    a=rng.normal(size=(30,4))
    b=rng.normal(size=(15,4))
    beta=rng.normal(size=4)
    sigma=.1
    y_cal=a@beta+sigma*rng.standard_normal(len(a))
    y_hold=b@beta+sigma*rng.standard_normal(len(b))
    fit=fit_linear(a,y_cal,sigma)
    got=covariance_score(b,y_hold,fit,sigma)
    cov=np.eye(len(b))+b@np.linalg.solve(a.T@a,b.T)
    z=(y_hold-b@fit.coef)/sigma
    exact=float(z@np.linalg.solve(cov,z))
    assert got["score"]==pytest.approx(exact,rel=1e-11)
    assert got["score"]<=got["naive_score"]+1e-12
    assert got["p95_sigma_inflation"]>=1


def test_calibration_parameter_uncertainty_known_null_and_wrong_basis():
    # The repeated experiment uses known sigma and extrapolating x. Its exact
    # 95% chi-square control is a diagnostic of covariance, not the audit cutoff.
    rng=np.random.default_rng(177)
    x=np.linspace(-.2,.2,16)
    t=np.linspace(-3,3,32)
    a=np.column_stack([np.ones(len(x)),x])
    b=np.column_stack([np.ones(len(t)),t])
    beta=np.array([1.,2.])
    sigma=.03
    cutoff=chi2.ppf(.95,len(t))
    naive=cov=wrong=0
    for _ in range(512):
        y=a@beta+sigma*rng.standard_normal(len(a))
        z=b@beta+sigma*rng.standard_normal(len(b))
        fit=fit_linear(a,y,sigma)
        q=covariance_score(b,z,fit,sigma)
        naive+=q["naive_score"]>cutoff
        cov+=q["score"]>cutoff
        qwrong=covariance_score(b,z+.5*t*t,fit,sigma)
        wrong+=qwrong["score"]>cutoff
    assert naive>200
    assert 8<=cov<=44
    assert wrong==512
    with pytest.raises(ValueError,match="rank-deficient"):
        fit_linear(np.column_stack([x,2*x]),x,sigma)


def test_frozen_topology_exponents_and_hidden_label_not_required():
    shape=FrozenShape("2.5*x0**1.5 + 2.5*cos(x0) + 1",1)
    assert shape.params=={"2.5":2.5}
    x=np.array([[1.],[2.],[3.]])
    assert np.allclose(shape.evaluate(x,{"2.5":3.0}),3*x[:,0]**1.5+3*np.cos(x[:,0])+1)
    assert shape.design(x,shape.params).shape==(3,3)
    rng=np.random.default_rng(17)
    xs=rng.uniform(1,5,size=(128,1))
    xa=rng.uniform(1,5,size=(128,1))
    truth=lambda t: 3*t[:,0]**2+1.5*t[:,0]
    y=truth(xs)+.01*rng.standard_normal(len(xs))
    ya=truth(xa)+.01*rng.standard_normal(len(xa))
    _,arms=calibrate_candidate("2.0*x0**2+1.0*x0",1,xs,y,xa,ya,.01)
    assert "fit" in arms["linear_original_shape"] and "fit" in arms["shape_then_linear"]
    assert arms["linear_original_shape"]["fit"].condition<100
    with pytest.raises(ValueError,match="unsupported"):
        FrozenShape("__import__('os')",1)


def test_real_r27_receipt_entry_and_fresh_holdout():
    old=old_receipt(ROOT)
    assert old["summary"]["reports"]==247
    cases,_=load_cases(ROOT)
    result=audit_case(cases[0],load_config(ROOT),0.05/(988*6),0.05/(988*2))
    assert len(result["panels"])==4
    assert all(p["testable"] and not p["truth_control_rejected"] and p["offset_control_rejected"] for p in result["panels"])
    assert len({p["points_sha256"] for p in result["panels"]})==4
    assert result["calibrations"]["shape_sha"]!=result["calibrations"]["amplitude_sha"]
    assert json.dumps(result,allow_nan=False)
