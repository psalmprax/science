"""Opt-in value-once proposer and composed QD search stage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apedp_dyn.grammar.proposer_interface import ProposerBase
from apedp_dyn.proposers.composed import formula_proposal
from apedp_dyn.proposers.quality_diversity import QualityDiversityProposer
from apedp_dyn.proposers.quality_diversity_stage import (
    quality_diversity_search_stage,
    ValueOnceSearchProposer,
)



def test_value_once_adapter_uses_view_search_and_preserves_provenance(monkeypatch: pytest.MonkeyPatch):
    from apedp_dyn.recursion import view_search

    def fake_search(X, y, names, functions):
        assert X.shape == (8, 1)
        assert names == ["x"]
        assert functions == ("sqrt", "exp")
        return {
            "candidates": [
                {"law": "sqrt(x)", "table_error": 0.01, "bits": 12.0, "size": 2, "view": "square"},
                {"law": "exp(x)", "table_error": 0.02, "bits": 13.0, "size": 2, "view": "log"},
            ],
            "seconds": 1.2,
            "view_seconds": 0.3,
            "leaves": 20,
            "bank": 30,
            "views": {"log": 1, "square": 1},
        }

    monkeypatch.setattr(view_search, "search", fake_search)
    frame = pd.DataFrame({"x": np.linspace(1.0, 3.0, 8), "__target__": np.linspace(2.0, 3.0, 8)})
    proposer = ValueOnceSearchProposer(functions=("sqrt", "exp"), use_views=True, max_candidates=1)
    results = proposer.fit_and_propose(frame)
    assert len(results) == 1
    assert results[0].formula == "sqrt(x)"
    assert results[0].metadata["target_view"] == "square"
    assert results[0].metadata["acceptance_authority"] is False
    assert proposer.last_run["candidate_count"] == 1


def test_value_once_adapter_rejects_nonfinite_training_data():
    frame = pd.DataFrame({"x": [1.0, 2.0, np.nan], "__target__": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="finite"):
        ValueOnceSearchProposer().fit_and_propose(frame)


def test_opt_in_stage_composes_baseline_value_once_archive_and_fit_guard(monkeypatch: pytest.MonkeyPatch):
    import apedp_dyn.discovery_l2.search_stage as search_stage
    from apedp_dyn.proposers.fit_guard import FitGuardProposer

    class FakeBaseline(ProposerBase):
        @property
        def proposer_id(self):
            return "baseline"

        def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
            return [formula_proposal("baseline", "x", ["x"])]

    monkeypatch.setattr(search_stage, "default_search_stage", lambda *args, **kwargs: (FakeBaseline(), "baseline label"))
    wrapped, label = quality_diversity_search_stage(10.0, cores=1, use_views=False)
    assert isinstance(wrapped, FitGuardProposer)
    assert isinstance(wrapped._inner, QualityDiversityProposer)
    assert "S5 value-once" in label and "opt-in experimental" in label


def test_quality_diversity_stage_does_not_replace_default_route():
    from apedp_dyn.discovery_l2 import default_route

    assert default_route.default_route() == default_route.DEFAULT_ROUTE
    assert default_route.DEFAULT_ROUTE == "refined"
