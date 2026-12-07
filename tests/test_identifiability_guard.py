"""Fail-closed candidate guard tests; no route or promotion authority."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apedp_dyn.discovery_l2 import adversarial_identifiability as identifiability
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers.identifiability_guard import (
    IdentifiabilityGuardProposer,
    identifiability_guard_search_stage,
)


class FixedProposals(ProposerBase):
    def __init__(self, formulas: list[str]) -> None:
        self._formulas = formulas

    @property
    def proposer_id(self) -> str:
        return "fixed_test_proposer"

    def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
        return [
            CandidateProposal(
                proposer_id=self.proposer_id,
                candidate_id=f"candidate-{index}",
                formula=formula,
                strategy_archetype=None,
                declared_scale_invariant=False,
                compute_score=lambda frame: np.asarray(frame["x"], dtype=float),
            )
            for index, formula in enumerate(self._formulas)
        ]


def _frame() -> pd.DataFrame:
    x = np.linspace(1.0, 5.0, 40)
    return pd.DataFrame({"x": x, "__target__": 2.0 * x + 1.0})


def _certificate(status: str, *, tested: int = 1):
    return identifiability.IdentifiabilityCertificate(
        law="2*x + 1",
        certified=status == identifiability.NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE,
        reason=f"test result: {status}",
        law_size=3,
        effective_law_size=3,
        table_error=0.0,
        rivals_tested=tested,
        status=status,
    )


def test_guard_keeps_only_scoped_no_rival_result_and_preserves_metadata(monkeypatch: pytest.MonkeyPatch):
    statuses = [
        identifiability.NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE,
        identifiability.REFUTED_BY_CONSTRUCTIVE_RIVAL,
        identifiability.ABSTAINED_INSUFFICIENT_EVIDENCE,
    ]
    calls: list[dict[str, object]] = []

    def fake_certify(law, names, X, y, **kwargs):
        calls.append({"law": law, "names": names, "X": X, "y": y, **kwargs})
        return _certificate(statuses[len(calls) - 1])

    monkeypatch.setattr(identifiability, "certify_identifiability", fake_certify)
    guard = IdentifiabilityGuardProposer(FixedProposals(["x", "x**2", "sin(x)"]))
    result = guard.fit_and_propose(_frame())

    assert [proposal.formula for proposal in result] == ["x"]
    record = result[0].metadata["adversarial_identifiability_guard"]
    assert record["status"] == identifiability.NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE
    assert record["acceptance_authority"] is False
    assert record["independent_confirmation_required"] is True
    assert guard.last_run["kept"] == 1
    assert guard.last_run["withheld"] == 2
    assert guard.last_run["status"] == "PROPOSALS_FILTERED"
    assert len(calls) == 3
    assert calls[0]["names"] == ["x"]
    assert len(calls[0]["candidates"]) == 2


def test_guard_abstains_when_no_candidate_has_completed_a_comparison(monkeypatch: pytest.MonkeyPatch):
    def no_comparison(law, names, X, y, **kwargs):
        return _certificate(identifiability.ABSTAINED_INSUFFICIENT_EVIDENCE, tested=0)

    monkeypatch.setattr(identifiability, "certify_identifiability", no_comparison)
    guard = IdentifiabilityGuardProposer(FixedProposals(["x", "x**2"]))
    assert guard.fit_and_propose(_frame()) == []
    assert guard.last_run["kept"] == 0
    assert guard.last_run["status_counts"] == {
        identifiability.ABSTAINED_INSUFFICIENT_EVIDENCE: 2
    }


def test_guard_check_exceptions_fail_closed_and_are_audited(monkeypatch: pytest.MonkeyPatch):
    def broken(*args, **kwargs):
        raise RuntimeError("test certifier failure")

    monkeypatch.setattr(identifiability, "certify_identifiability", broken)
    guard = IdentifiabilityGuardProposer(FixedProposals(["x"]))
    assert guard.fit_and_propose(_frame()) == []
    decision = guard.last_run["decisions"][0]
    assert decision["status"] == identifiability.ABSTAINED_INSUFFICIENT_EVIDENCE
    assert "RuntimeError" in decision["reason"]


def test_guard_validates_frame_and_caps_peer_candidates():
    guard = IdentifiabilityGuardProposer(FixedProposals(["x"]), max_peer_candidates=1)
    with pytest.raises(ValueError, match="target column"):
        guard.fit_and_propose(pd.DataFrame({"x": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="finite"):
        guard.fit_and_propose(pd.DataFrame({"x": [1.0, 2.0, np.nan], "__target__": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError, match="max_peer_candidates"):
        IdentifiabilityGuardProposer(FixedProposals(["x"]), max_peer_candidates=0)


def test_composed_guard_search_stage_is_opt_in(monkeypatch: pytest.MonkeyPatch):
    import apedp_dyn.proposers.quality_diversity_stage as quality_stage

    class EmptyProposer(ProposerBase):
        @property
        def proposer_id(self) -> str:
            return "empty"

        def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
            return []

    monkeypatch.setattr(
        quality_stage,
        "quality_diversity_search_stage",
        lambda *args, **kwargs: (EmptyProposer(), "base opt-in stage"),
    )
    guarded, label = identifiability_guard_search_stage(10.0, max_peer_candidates=4)
    assert isinstance(guarded, IdentifiabilityGuardProposer)
    assert "fail-closed identifiability guard" in label
    assert "no promotion authority" in label
