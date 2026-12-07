"""Opt-in composition of the measured search with value-once search and QD selection.

Status: experimental. Not the default route; no promotion authority.

This stage adds the complementary candidate generator measured in the search
recall ledger (S5/S8) beside the existing search stage, then applies the
proposer-only quality-diversity archive and the existing fit guard. It does not
replace the route's confirmation or referee. It is intentionally opt-in because
the added CPU budget and its final reporting effect have not been established by
a fresh, preregistered study.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers.composed import CompositeProposer, formula_proposal
from apedp_dyn.proposers.quality_diversity import QualityDiversityProposer

DEFAULT_TARGET = "__target__"
DEFAULT_CANDIDATE_CAP = 32
DEFAULT_ARCHIVE_CAP = 24
SEARCH_VOCABULARIES = ("fair", "extended")


class ValueOnceSearchProposer(ProposerBase):
    """Adapt S5 or S8 candidate generation to the common proposer contract."""

    def __init__(
        self,
        *,
        functions: Sequence[str] | None = None,
        vocabulary: str = "fair",
        use_views: bool = True,
        max_candidates: int = 20,
        target_col: str = DEFAULT_TARGET,
    ) -> None:
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")
        if not isinstance(target_col, str) or not target_col:
            raise ValueError("target_col must be a non-empty string")
        if vocabulary not in SEARCH_VOCABULARIES:
            raise ValueError(f"vocabulary must be one of {SEARCH_VOCABULARIES}")
        if functions is not None and (
            not functions or not all(isinstance(name, str) and name for name in functions)
        ):
            raise ValueError("functions must be a non-empty sequence of function names")
        self._functions = None if functions is None else tuple(functions)
        self._vocabulary = "custom" if functions is not None else vocabulary
        self._use_views = bool(use_views)
        self._max_candidates = max_candidates
        self._target_col = target_col
        self.last_run: dict[str, Any] = {}

    @property
    def proposer_id(self) -> str:
        return "value_once_views" if self._use_views else "value_once"

    def fit_and_propose(
        self,
        train_data: Any,
        target_col: str | None = None,
        guesses: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Sequence[CandidateProposal]:
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or self._target_col
        if target not in frame.columns:
            raise ValueError(f"target column {target!r} is missing")
        raw_features = [column for column in frame.columns if column != target]
        if not raw_features or not all(isinstance(column, str) and column for column in raw_features):
            raise ValueError("feature columns must be non-empty strings")
        feature_names = list(raw_features)
        try:
            X = frame[feature_names].to_numpy(dtype=float)
            y = frame[target].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("features and target must contain numeric values") from exc
        if (
            X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < 3
            or not np.all(np.isfinite(X)) or not np.all(np.isfinite(y))
        ):
            raise ValueError("features and target must be aligned, finite, and have at least three rows")

        from apedp_dyn.recursion import value_once_search, view_search

        default_functions = (
            value_once_search.FUNCTIONS
            if self._vocabulary == "extended"
            else value_once_search.IN_FORCE_FUNCTIONS
        )
        functions = self._functions if self._functions is not None else default_functions
        unknown = set(functions).difference(value_once_search.FUNCTIONS)
        if unknown:
            raise ValueError(f"unsupported value-once function names: {sorted(unknown)}")
        if self._use_views:
            result = view_search.search(X, y, feature_names, functions)
        else:
            result = value_once_search.search(X, y, feature_names, functions)

        output: list[CandidateProposal] = []
        for candidate in result.get("candidates", [])[: self._max_candidates]:
            formula = str(candidate.get("law") or "")
            if not formula:
                continue
            metadata: dict[str, Any] = {
                "engine": self.proposer_id,
                "operator_vocabulary": self._vocabulary,
                "table_error": candidate.get("table_error"),
                "description_bits": candidate.get("bits"),
                "formula_size": candidate.get("size"),
                "development_rows_only": True,
                "acceptance_authority": False,
            }
            if "view" in candidate:
                metadata["target_view"] = candidate["view"]
            output.append(formula_proposal(self.proposer_id, formula, feature_names, metadata))

        self.last_run = {
            "engine": self.proposer_id,
            "vocabulary": self._vocabulary,
            "functions": list(functions),
            "candidate_count": len(output),
            "max_candidates": self._max_candidates,
            "seconds": result.get("seconds"),
            "view_seconds": result.get("view_seconds", 0.0),
            "leaves": result.get("leaves"),
            "bank": result.get("bank"),
            "views": result.get("views", {}),
            "acceptance_authority": False,
        }
        return output


def quality_diversity_search_stage(
    budget_seconds: float,
    *,
    cores: int | None = None,
    seed: int = 0,
    use_views: bool = True,
    vocabulary: str = "fair",
    candidate_cap: int = DEFAULT_CANDIDATE_CAP,
    archive_cap: int = DEFAULT_ARCHIVE_CAP,
) -> tuple[Any, str]:
    """Build the baseline search plus S5/S8, archived by niche; never selected by default."""
    from apedp_dyn.discovery_l2.search_stage import default_search_stage
    from apedp_dyn.proposers.fit_guard import FitGuardProposer

    baseline, label = default_search_stage(budget_seconds, cores=cores, seed=seed)
    value_once = ValueOnceSearchProposer(
        use_views=use_views, vocabulary=vocabulary, max_candidates=candidate_cap
    )
    composite = CompositeProposer([baseline, value_once], max_proposals=candidate_cap)
    archive = QualityDiversityProposer(composite, max_proposals=archive_cap, target_col=DEFAULT_TARGET)
    return FitGuardProposer(archive), (
        f"{label} + {'S8 target views' if use_views else 'S5 value-once'} "
        f"({vocabulary} vocabulary) + quality-diversity archive "
        f"(opt-in experimental; baseline budget {budget_seconds:g} s)"
    )
