"""Quality-diversity candidate archive: niches, provenance, and fail-closed inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers.portfolio import FixedFormulasProposer
from apedp_dyn.proposers.quality_diversity import QualityDiversityProposer


class NonFiniteProposer(ProposerBase):
    @property
    def proposer_id(self) -> str:
        return "non_finite"

    def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
        return [
            CandidateProposal(
                proposer_id=self.proposer_id,
                candidate_id="non-finite:1",
                formula="x",
                strategy_archetype=None,
                declared_scale_invariant=False,
                compute_score=lambda frame: np.full(len(frame), np.nan),
            )
        ]


def _frame(target: np.ndarray | None = None) -> pd.DataFrame:
    x = np.linspace(1.0, 4.0, 40)
    y = x**3 if target is None else target
    return pd.DataFrame({"x": x, "target": y})


def test_one_elite_per_niche_keeps_best_development_fit():
    frame = _frame()
    archive = QualityDiversityProposer(FixedFormulasProposer(["x**2", "x**3"]), max_proposals=10)
    proposals = archive.fit_and_propose(frame)
    assert [proposal.formula for proposal in proposals] == ["x**3"]
    assert proposals[0].metadata["quality_diversity_archive"]["development_relative_rmse"] == 0.0
    assert proposals[0].metadata["quality_diversity_archive"]["acceptance_authority"] is False
    assert archive.last_run["niches"] == 1
    assert archive.last_run["selected"] == 1


def test_distinct_function_families_survive_the_archive():
    frame = _frame()
    formulas = ["x**2", "sin(x)", "exp(x)", "tanh(x)", "log(x)"]
    archive = QualityDiversityProposer(FixedFormulasProposer(formulas), max_proposals=10)
    proposals = archive.fit_and_propose(frame)
    families = {
        proposal.metadata["quality_diversity_archive"]["descriptor"]["function_family"]
        for proposal in proposals
    }
    assert families == {"algebraic", "trigonometric", "exponential_logarithmic", "hyperbolic"}
    assert len(proposals) == 4


def test_symbolically_duplicate_formulas_are_kept_once():
    archive = QualityDiversityProposer(FixedFormulasProposer(["x + x", "2*x"]))
    proposals = archive.fit_and_propose(_frame())
    assert len(proposals) == 1
    assert archive.last_run["duplicate_formulas"] == 1


def test_non_finite_proposal_is_dropped_and_never_accepted():
    archive = QualityDiversityProposer(NonFiniteProposer())
    assert archive.fit_and_propose(_frame()) == []
    assert archive.last_run["dropped_total"] == 1
    assert archive.last_run["dropped"][0]["reason"] == "prediction has wrong shape or non-finite values"


def test_invalid_target_contract_fails_closed():
    archive = QualityDiversityProposer(FixedFormulasProposer(["x"]))
    with pytest.raises(ValueError, match="target column"):
        archive.fit_and_propose(pd.DataFrame({"x": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="finite vector"):
        archive.fit_and_propose(pd.DataFrame({"x": [1.0, 2.0], "target": [1.0, np.nan]}))


def test_archive_is_deterministic_and_does_not_change_formula_text():
    formulas = ["x", "x**2", "sin(x)", "exp(x)", "tanh(x)"]
    frame = _frame()
    archive = QualityDiversityProposer(FixedFormulasProposer(formulas), max_proposals=4)
    first = archive.fit_and_propose(frame)
    second = archive.fit_and_propose(frame)
    assert [p.formula for p in first] == [p.formula for p in second]
    selected = [p.formula for p in first]
    assert set(selected).issubset(set(formulas))
    assert len(selected) == 4  # one representative per structural family/niche
    assert archive.last_run["status"] == "PROPOSALS_ONLY"
    assert archive.last_run["acceptance_authority"] is False


def test_complex_and_raising_proposals_are_rejected_without_aborting():
    class BadProposer(ProposerBase):
        @property
        def proposer_id(self):
            return "bad"

        def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
            frame = train_data

            def complex_score(_):
                return np.full(len(frame), 1.0 + 1.0j)

            def raising_score(_):
                raise RuntimeError("untrusted predictor")

            common = {
                "proposer_id": "bad",
                "strategy_archetype": None,
                "declared_scale_invariant": False,
            }
            return [
                CandidateProposal(candidate_id="complex", formula="x", compute_score=complex_score, **common),
                CandidateProposal(candidate_id="raise", formula="x + 1", compute_score=raising_score, **common),
            ]

    archive = QualityDiversityProposer(BadProposer())
    assert archive.fit_and_propose(_frame()) == []
    assert archive.last_run["dropped_total"] == 2
    assert archive.last_run["dropped"][0]["reason"] == "prediction has wrong shape or is not finite-real"
    assert "prediction failed (RuntimeError)" == archive.last_run["dropped"][1]["reason"]
