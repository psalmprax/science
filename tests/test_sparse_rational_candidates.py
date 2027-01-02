"""Sparse rational search: independent exact representation and fresh rows."""
import numpy as np
import pytest
import sympy as sp

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.sparse_rational_candidates import (
    rational_representation_certificate,
    sparse_rational_candidates,
)


def test_sparse_rational_recovers_compositional_ratio_and_keeps_float_uncertainty():
    rng=np.random.default_rng(5351)
    X=rng.uniform(1,5,(100,2))
    y=(2.7*X[:,0]+1.1*X[:,1]**2)/(1+.4*X[:,0]*X[:,1])
    records=sparse_rational_candidates(X,y)
    assert 0<len(records)<=4
    first=records[0]
    assert first["table_error"]<1e-7
    proof=first["representation_certificate"]
    assert proof["exact_probe_count"]>=3
    assert proof==rational_representation_certificate(proof["numerator"],proof["denominator"],first["law"])
    # Exact representation proof must not turn inferred decimals into fixed
    # mathematical constants in the existing uncertainty gate.
    _,theta=cb._parsed(first["law"],("x0","x1"))
    assert len(theta)>=3
    x,z=sp.symbols("x0 x1")
    f=sp.lambdify((x,z),sp.sympify(first["law"]),"numpy")
    probe=rng.uniform(.5,7,(80,2))
    np.testing.assert_allclose(f(*probe.T),(2.7*probe[:,0]+1.1*probe[:,1]**2)/(1+.4*probe[:,0]*probe[:,1]),rtol=1e-6,atol=1e-6)


def test_certificate_refuses_wrong_ratio_and_invalid_input():
    with pytest.raises(ValueError):
        rational_representation_certificate([((1,0),"2.0")],[((0,0),"1")],"3*x0")
    with pytest.raises(ValueError):
        sparse_rational_candidates(np.ones((100,1)),np.ones(100))
    with pytest.raises(ValueError):
        sparse_rational_candidates(np.full((100,2),np.nan),np.ones(100))
    assert sparse_rational_candidates(np.ones((100,2)),np.zeros(100))==[]
