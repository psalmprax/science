"""Independent calibration-only challenge design controls."""
from pathlib import Path

import numpy as np

from apedp_dyn.calibration_challenge_audit import audit_case, design_points, local_quadratic
from apedp_dyn.independent_equation_audit import load_cases, load_config
from apedp_dyn.independent_parameter_audit import FrozenShape

ROOT=Path(__file__).resolve().parents[1]


def test_local_quadratic_known_exact_and_selection_has_no_holdout():
    rng=np.random.default_rng(42)
    x=rng.uniform(-2,2,(400,2))
    y=2+x[:,0]-3*x[:,1]+.5*x[:,0]*x[:,1]+x[:,1]**2
    points=rng.uniform(-2,2,(100,2))
    expected=2+points[:,0]-3*points[:,1]+.5*points[:,0]*points[:,1]+points[:,1]**2
    pred=local_quadratic(x,y,points)
    assert np.max(np.abs(pred-expected))<1e-6
    shape=FrozenShape("2.0*x0-3.0*x1",2)
    d=design_points(shape,shape.params,x,y,points,.1,"case","inside")
    assert all(len(set(order))==100 for order in d.values())
    assert d["disagreement"][0]!=d["random"][0]


def test_real_calibration_challenge_entry():
    cases,_=load_cases(ROOT)
    row=audit_case(cases[3],load_config(ROOT),0.05/(247*8))
    assert len(row["panels"])==4
    assert all(p["eligible"]==256 for p in row["panels"])
    assert all(p["status"]=="TESTED" and not p["truth_control_rejected"] and p["offset_control_rejected"] for p in row["panels"])
