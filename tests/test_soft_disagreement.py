"""Soft measurement policy: never confuse selection with independent evidence."""
from types import SimpleNamespace

import numpy as np

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.soft_disagreement import _soft_row, hybrid_soft


def test_soft_row_requires_existing_confirmation_and_skips_barred_points(monkeypatch):
    head=SimpleNamespace(prediction=np.array([0.,0.,0.,0.]),valued=np.ones(4,dtype=bool),tolerance=lambda _n:np.ones(4))
    rival=SimpleNamespace(prediction=np.array([1.,10.,6.,20.]),valued=np.ones(4,dtype=bool),tolerance=lambda _n:np.ones(4))
    run=SimpleNamespace(pool=np.array([[.5],[3.],[6.],[7.]]),ranges=[(1.,5.)],
                        barred=np.array([False,False,False,True]),alive=[head,rival],noise=1.,
                        confirmed=lambda *_a,**_k:False)
    monkeypatch.setattr(cb,"_agree",lambda *_:False)
    assert _soft_row(run,head) is None
    run.confirmed=lambda *_a,**_k:True
    assert _soft_row(run,head)==2
    monkeypatch.setattr(cb,"_agree",lambda *_:True)
    assert _soft_row(run,head) is None


def test_single_candidate_preserves_h4_results_and_budget():
    X=np.linspace(1.,5.,100)[:,None]
    y=2*X[:,0]
    candidate={"law":"2*x0","size":1,"table_error":0.0}
    for budget in range(5):
        old=cb.hybrid([candidate],["x0"],X,y,[(1.,5.)],lambda row:float(2*row[0]),incumbent=candidate,measurements=budget)
        new=hybrid_soft([candidate],["x0"],X,y,[(1.,5.)],lambda row:float(2*row[0]),incumbent=candidate,measurements=budget)
        assert old.as_dict()==new.as_dict()
        finite=hybrid_soft([candidate],["x0"],X,y,[(1.,5.)],lambda row:float(2*row[0]),incumbent=candidate,measurements=budget,finite_first=True)
        assert old.as_dict()==finite.as_dict()
        assert len(new.asked)<=budget
    no_read=hybrid_soft([candidate],["x0"],X,y,[(1.,5.)],lambda _row:None,incumbent=candidate)
    assert no_read.report is None
