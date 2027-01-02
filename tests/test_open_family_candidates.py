"""Bounded open grammar generation is deterministic and truth-free."""
import numpy as np
import pytest
import sympy as sp

from apedp_dyn.discovery_l2.open_family_candidates import open_family_candidates


def test_compositional_grammar_recovers_alternative_compositions_on_fresh_rows():
    rng=np.random.default_rng(82301)
    X=rng.uniform(1,5,(100,2))
    y=2.2*np.sin(X[:,0]+X[:,1])
    records=open_family_candidates(X,y)
    assert records==open_family_candidates(X,y)
    assert 0<len(records)<=4
    assert min(c["table_error"] for c in records)<1e-8
    for c in records:
        f=sp.lambdify(sp.symbols("x0 x1"),sp.sympify(c["law"]),"numpy")
        actual=float(np.sqrt(np.mean((f(*X.T)-y)**2))/np.sqrt(np.mean(y*y)))
        assert actual==pytest.approx(c["table_error"],abs=1e-9)
    f=sp.lambdify(sp.symbols("x0 x1"),sp.sympify(records[0]["law"]),"numpy")
    probe=rng.uniform(.5,7,(80,2))
    np.testing.assert_allclose(f(*probe.T),2.2*np.sin(probe[:,0]+probe[:,1]),rtol=1e-7,atol=1e-7)


def test_bad_input_and_constant_response_handled():
    with pytest.raises(ValueError):
        open_family_candidates(np.ones((100,1)),np.ones(100))
    with pytest.raises(ValueError):
        open_family_candidates(np.full((100,2),np.nan),np.ones(100))
    assert open_family_candidates(np.ones((100,2)),np.zeros(100))==[]
    assert open_family_candidates(np.ones((100,2)),np.ones(100))==[]
