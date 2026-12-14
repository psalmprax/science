"""Experimental structure transfer with development-only coefficient refitting."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase, StrategyArchetype
from apedp_dyn.lab.formula import evaluate, rename


class TransferProposer(ProposerBase):
    def __init__(self, formula: str, mapping: Mapping[str, str], outcome: str, source: str) -> None:
        self.template = rename(formula, mapping)
        self.outcome = outcome
        self.source = source

    @property
    def proposer_id(self) -> str:
        return "development_transfer"

    def fit_and_propose(
        self, train_data: Any, target_col: str = "target", **kwargs: Any
    ) -> list[CandidateProposal]:
        frame = pd.DataFrame(train_data)
        inputs = frame.drop(columns=target_col)
        y = frame[target_col].to_numpy(dtype=float)
        value = evaluate(self.template, inputs)
        if np.all(value == value[0]):
            return []
        base = np.column_stack([np.ones(len(y)), value])
        forms = [self.template]
        # Failed development hypotheses trigger a search for a residual correction.
        # Neither the rejected model's readings nor any confirmation outcome is reused.
        if self.outcome == "no_survivor":
            forms = list(inputs)
        options = []
        for term in forms:
            corrected = self.outcome == "no_survivor"
            design = np.column_stack([base, inputs[term]]) if corrected else base
            coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
            if rank != design.shape[1]:
                continue
            formula = f"{coef[0]:.17g}+({coef[1]:.17g})*({self.template})"
            if corrected:
                formula += f"+({coef[2]:.17g})*{term}"
            options.append((np.linalg.norm(y - design @ coef), formula))
        if not options:
            return []
        _, formula = min(options)
        from hashlib import sha256

        return [
            CandidateProposal(
                proposer_id=self.proposer_id,
                candidate_id=sha256(formula.encode()).hexdigest(),
                formula=formula,
                strategy_archetype=StrategyArchetype.PHYSICAL_INVARIANT,
                declared_scale_invariant=False,
                compute_score=lambda df: evaluate(formula, df[list(inputs)]),
                metadata={
                    "transfer": f"{self.source} ({self.outcome}) → refit on current development rows",
                    "selection_pool_size": len(forms),
                },
            )
        ]
