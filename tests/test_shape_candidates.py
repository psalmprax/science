"""Experimental shape proposal invariants; no default route changes."""
import numpy as np
import pytest
import sympy as sp

from apedp_dyn.discovery_l2.shape_candidates import shape_candidates


def test_shape_candidates_accurate_residual_and_deterministic_order():
    rng=np.random.default_rng(6250)
    X=rng.uniform(1,5,(100,1))
    y=2.1*np.tanh((X[:,0]-2.7)/0.9)
    first=shape_candidates(X,y,"x0")
    assert first==shape_candidates(X,y,"x0")
    assert 0<len(first)<=4
    assert min(c["table_error"] for c in first)<1e-8
    for candidate in first:
        fn=sp.lambdify(sp.Symbol("x0"),sp.sympify(candidate["law"]),"numpy")
        actual=float(np.sqrt(np.mean((fn(X[:,0])-y)**2))/np.sqrt(np.mean(y*y)))
        assert actual==pytest.approx(candidate["table_error"],abs=1e-10)
    # First candidate fits beyond the table independently; coefficients
    # were fitted on the table, not these unseen points.
    probe=np.linspace(-1,7,200)
    fn=sp.lambdify(sp.Symbol("x0"),sp.sympify(first[0]["law"]),"numpy")
    np.testing.assert_allclose(fn(probe),2.1*np.tanh((probe-2.7)/0.9),rtol=1e-7,atol=1e-7)


def test_shape_candidates_invalid_inputs_fail_closed():
    X=np.linspace(1,5,50)[:,None]
    with pytest.raises(ValueError):
        shape_candidates(X,np.full(len(X),np.nan),"x0")
    with pytest.raises(ValueError):
        shape_candidates(np.concatenate([X,X],axis=1),X[:,0],"x0")
    with pytest.raises(ValueError):
        shape_candidates(X,X[:,0],"x1")
    with pytest.raises(ValueError):
        shape_candidates(X,X[:,0],"x0",limit=5)
    assert shape_candidates(np.ones_like(X),X[:,0],"x0")==[]
    assert shape_candidates(X,np.zeros(len(X)),"x0")==[]


def test_projected_geometry_recovers_signed_difference_on_fresh_rows():
    from apedp_dyn.discovery_l2.shape_candidates import projected_candidates
    rng=np.random.default_rng(6251)
    X=rng.uniform(1,5,(100,2))
    d=X[:,0]-X[:,1]
    y=2.3*d*d/(1+(d/3.6)**2)
    reports=projected_candidates(X,y)
    assert 0<len(reports)<=4
    for report in reports:
        fn=sp.lambdify(sp.symbols("x0 x1"),sp.sympify(report["law"]),"numpy")
        actual=float(np.sqrt(np.mean((fn(*X.T)-y)**2))/np.sqrt(np.mean(y*y)))
        assert actual==pytest.approx(report["table_error"],abs=1e-10)
    assert reports[0]["table_error"]<1e-9
    probe=rng.uniform(-1,7,(150,2))
    delta=probe[:,0]-probe[:,1]
    fn=sp.lambdify(sp.symbols("x0 x1"),sp.sympify(reports[0]["law"]),"numpy")
    np.testing.assert_allclose(fn(*probe.T),2.3*delta*delta/(1+(delta/3.6)**2),rtol=1e-8,atol=1e-8)


def test_projected_geometry_rejects_bad_dimensions_and_nonfinite_data():
    from apedp_dyn.discovery_l2.shape_candidates import projected_candidates
    with pytest.raises(ValueError):
        projected_candidates(np.ones((100,1)),np.ones(100))
    with pytest.raises(ValueError):
        projected_candidates(np.full((100,2),np.nan),np.ones(100))
    assert projected_candidates(np.ones((100,2)),np.ones(100))==[]
