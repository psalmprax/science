"""Variable projection and fresh real-receipt domain control."""
from pathlib import Path

import numpy as np
import pytest

from apedp_dyn.domain_aware_parameter_audit import audit_case, calibration, variable_project
from apedp_dyn.independent_equation_audit import Expression, load_cases, load_config
from apedp_dyn.independent_parameter_audit import FrozenShape, fit_linear

ROOT=Path(__file__).resolve().parents[1]


def test_variable_projection_preserves_topology_and_recovers_frequency():
    rng=np.random.default_rng(2029)
    x=rng.uniform(.5,7,size=(2048,1))
    y=3*np.cos(.9*x[:,0])+.25*x[:,0]+.01*rng.standard_normal(len(x))
    shape=FrozenShape("2.5*cos(0.7*x0)+0.4*x0",1)
    params,receipt=variable_project(shape,x,y,.01)
    assert receipt["parameters"]==1
    assert params["2.5"]==2.5 and params["0.4"]==0.4
    assert params["0.7"]==pytest.approx(.9,abs=.002)
    assert receipt["sse_after"]<receipt["sse_before"]/100
    # Independent second calibration, not reusing shape residuals.
    xx=rng.uniform(.5,7,size=(2048,1))
    yy=3*np.cos(.9*xx[:,0])+.25*xx[:,0]+.01*rng.standard_normal(len(xx))
    f=fit_linear(shape.design(xx,params),yy,.01)
    assert f.coef[0]*2.5==pytest.approx(3.,abs=.005)
    assert f.coef[1]*.4==pytest.approx(.25,abs=.002)


def test_wider_source_refusal_and_exact_measurement_budget():
    cfg=load_config(ROOT)
    # Inside [1,5] valid but some wider x below .8 are genuinely invalid.
    t=Expression("sqrt(x0-0.8)",1)
    x,y,r=calibration(t,"domain-control",1,.01,"shape",cfg,True)
    assert len(x)==len(y)==2048
    assert r["inside"]==1024 and r["wider"]==1024
    assert r["wider_attempted"]==1024+r["wider_refused"]
    assert r["wider_refused"]>0
    assert np.min(x[:,0])>=.8 and np.max(x[:,0])<=7


def test_actual_receipt_domain_aware_entry():
    cases,_=load_cases(ROOT)
    row=audit_case(cases[0],load_config(ROOT),0.05/(988*8),0.05/(988*2))
    assert len(row["panels"])==4
    assert all(p["testable"] and not p["truth_control_rejected"] and p["offset_control_rejected"] for p in row["panels"])
    assert row["calibrations"]["wide_shape"]["sha256"]!=row["calibrations"]["wide_amplitude"]["sha256"]
    assert row["calibrations"]["wide_shape"]["inside"]+row["calibrations"]["wide_shape"]["wider"]==2048
