"""Experimental ridge proposals preserve training residual and unseen behavior."""
import numpy as np
import pytest
import sympy as sp

from apedp_dyn.discovery_l2.ridge_geometry import ridge_geometry_candidates


def test_product_geometry_recovers_joint_oscillation_on_unseen_rows():
    rng=np.random.default_rng(9521)
    X=rng.uniform(1,5,(100,2))
    y=1.3*np.sin(.22*X[:,0]*X[:,1]+.3)
    records=ridge_geometry_candidates(X,y)
    assert records==ridge_geometry_candidates(X,y)
    assert 0<len(records)<=2
    assert records[0]["table_error"]<1e-8
    for record in records:
        f=sp.lambdify(sp.symbols("x0 x1"),sp.sympify(record["law"]),"numpy")
        actual=float(np.sqrt(np.mean((f(*X.T)-y)**2))/np.sqrt(np.mean(y*y)))
        assert actual==pytest.approx(record["table_error"],abs=1e-10)
    probe=rng.uniform(.5,7,(120,2))
    f=sp.lambdify(sp.symbols("x0 x1"),sp.sympify(records[0]["law"]),"numpy")
    np.testing.assert_allclose(f(*probe.T),1.3*np.sin(.22*probe[:,0]*probe[:,1]+.3),rtol=1e-7,atol=1e-7)


def test_invalid_and_zero_variance_cases_are_refused():
    with pytest.raises(ValueError):
        ridge_geometry_candidates(np.ones((100,1)),np.ones(100))
    with pytest.raises(ValueError):
        ridge_geometry_candidates(np.full((100,2),np.nan),np.ones(100))
    with pytest.raises(ValueError):
        ridge_geometry_candidates(np.ones((100,2)),np.ones(100),limit=3)
    assert ridge_geometry_candidates(np.ones((100,2)),np.ones(100))==[]
    assert ridge_geometry_candidates(np.ones((100,2)),np.zeros(100))==[]
