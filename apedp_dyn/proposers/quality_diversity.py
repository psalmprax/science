"""Quality-diversity archive for symbolic candidate proposals.

Status: experimental. Not in force and not an acceptance or promotion gate.

The archive addresses a narrow weakness in a flat top-k list: candidates from one
structural family can occupy most of the available slots. It keeps the best
development-fit candidate in each coarse structural niche, then returns the best
niche representatives under a fixed cap.

Niches use formula size, numeric-constant count, variable occurrences, variable
count, and broad function family. Quality is recomputed from the candidate's
prediction on the supplied development frame; proposer-supplied scores and
metadata are not used to rank it. The candidate still goes to the ordinary
independent confirmation/referee path. A low development error is never a
scientific verdict.

This is an archive selector, not a discovery engine: it cannot recover a law
that no upstream proposer generated. It must be evaluated at equal total
compute against the unwrapped portfolio and the longer-search control before
any route can use it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pandas as pd
import sympy as sp

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase

_TRIGONOMETRIC = {"sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan"}
_EXPONENTIAL = {"exp", "log", "log10", "log2"}
_HYPERBOLIC = {"sinh", "cosh", "tanh", "coth", "asinh", "acosh", "atanh"}
_SPECIAL = {"erf", "erfc", "gamma", "loggamma", "besselj", "bessely"}


def _band(value: int, cuts: tuple[int, ...]) -> str:
    """Map a non-negative descriptor to stable, human-readable bins."""
    if value < 0:
        raise ValueError("niche descriptors must be non-negative")
    lower = 0
    for upper in cuts:
        if value <= upper:
            return f"{lower}-{upper}"
        lower = upper + 1
    return f"{lower}+"


def _function_family(expr: sp.Expr) -> str:
    """A coarse family label; it is a diversity descriptor, not a grammar constraint."""
    names: set[str] = {
        str(node.func.__name__) for node in sp.preorder_traversal(expr)
        if getattr(node, "is_Function", False)
    }
    if not names:
        return "algebraic"
    families: set[str] = set()
    for name in names:
        if name in _TRIGONOMETRIC:
            families.add("trigonometric")
        elif name in _EXPONENTIAL:
            families.add("exponential_logarithmic")
        elif name in _HYPERBOLIC:
            families.add("hyperbolic")
        elif name in _SPECIAL:
            families.add("special")
        else:
            families.add("other")
    return next(iter(families)) if len(families) == 1 else "mixed"


def _canonical_key(expr: sp.Expr) -> str:
    """A cheap symbolic duplicate key; equality not proved by this key is left unresolved."""
    try:
        compact = sp.cancel(sp.factor_terms(expr))
    except (TypeError, ValueError, ArithmeticError, RecursionError):
        compact = expr
    return str(sp.srepr(compact))


def _descriptor(expr: sp.Expr) -> dict[str, Any]:
    """Describe structure for an archive niche without assigning scientific meaning."""
    size = int(sp.count_ops(expr)) + len(expr.atoms(sp.Float))
    constants = len(expr.atoms(sp.Number))
    occurrences = sum(1 for node in sp.preorder_traversal(expr) if node.is_Symbol)
    variables = len(expr.free_symbols)
    family = _function_family(expr)
    return {
        "size": size,
        "size_band": _band(size, (4, 9, 19)),
        "numeric_constants": constants,
        "constant_band": _band(constants, (0, 1, 3)),
        "variable_occurrences": occurrences,
        "occurrence_band": _band(occurrences, (1, 3, 7)),
        "variables": variables,
        "variable_band": _band(variables, (1, 2, 3)),
        "function_family": family,
    }


def _niche(descriptor: dict[str, Any]) -> str:
    """Stable niche identifier from the published descriptors."""
    return "|".join((
        f"size={descriptor['size_band']}",
        f"constants={descriptor['constant_band']}",
        f"variables={descriptor['variable_band']}",
        f"occurrences={descriptor['occurrence_band']}",
        f"family={descriptor['function_family']}",
    ))


class QualityDiversityProposer(ProposerBase):
    """Wrap a proposer and retain one development-fit elite per structural niche.

    The wrapper only changes which proposals are handed to the caller. It does
    not validate, accept, reject, or promote any formula.
    """

    def __init__(self, inner: ProposerBase, max_proposals: int = 10, target_col: str = "target") -> None:
        if not isinstance(inner, ProposerBase):
            raise TypeError("inner must implement ProposerBase")
        if isinstance(max_proposals, bool) or not isinstance(max_proposals, int) or max_proposals < 1:
            raise ValueError("max_proposals must be a positive integer")
        if not isinstance(target_col, str) or not target_col:
            raise ValueError("target_col must be a non-empty string")
        self._inner = inner
        self._max = max_proposals
        self._target_col = target_col
        self.last_run: dict[str, Any] = {}

    @property
    def proposer_id(self) -> str:
        return "quality_diversity_archive"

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
        if not all(isinstance(column, str) for column in frame.columns):
            raise ValueError("all frame column names must be strings")
        feature_names = [column for column in frame.columns if column != target]
        try:
            y = frame[target].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("target column must contain numeric values") from exc
        if y.ndim != 1 or len(y) == 0 or not np.all(np.isfinite(y)):
            raise ValueError("target column must be a non-empty finite vector")

        proposals = list(self._inner.fit_and_propose(
            frame, target_col=target, guesses=guesses, **kwargs
        ))
        symbols = {name: sp.Symbol(name) for name in feature_names}
        target_rms = float(np.sqrt(np.mean(np.square(y))))
        scale = max(target_rms, 1e-12)
        archive: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        dropped: list[dict[str, str]] = []
        duplicates = 0
        eligible = 0

        for proposal in proposals:
            if not isinstance(proposal, CandidateProposal):
                dropped.append({"candidate_id": "", "reason": "not a CandidateProposal"})
                continue
            candidate_id = str(proposal.candidate_id)[:96]
            try:
                expr = sp.sympify(proposal.formula, locals=symbols)
            except (sp.SympifyError, TypeError, ValueError, SyntaxError):
                dropped.append({"candidate_id": candidate_id, "reason": "formula could not be parsed"})
                continue
            if not expr.free_symbols.issubset(set(symbols.values())):
                dropped.append({"candidate_id": candidate_id, "reason": "formula uses undeclared variables"})
                continue
            key = _canonical_key(expr)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            try:
                raw_prediction = np.asarray(proposal.compute_score(frame), dtype=complex)
            except Exception as exc:  # noqa: BLE001 - malformed proposer output must not abort the portfolio
                dropped.append({"candidate_id": candidate_id, "reason": f"prediction failed ({type(exc).__name__})"})
                continue
            if (
                raw_prediction.shape != y.shape
                or not np.all(np.isfinite(raw_prediction.real))
                or not np.all(np.isfinite(raw_prediction.imag))
            ):
                dropped.append({"candidate_id": candidate_id, "reason": "prediction has wrong shape or non-finite values"})
                continue
            if np.any(np.abs(raw_prediction.imag) > 1e-12):
                dropped.append({"candidate_id": candidate_id, "reason": "prediction has wrong shape or is not finite-real"})
                continue
            prediction = raw_prediction.real
            with np.errstate(over="ignore", invalid="ignore"):
                relative_rmse = float(np.sqrt(np.mean(np.square(prediction - y))) / scale)
            if not math.isfinite(relative_rmse):
                dropped.append({"candidate_id": candidate_id, "reason": "development error is non-finite"})
                continue

            descriptor = _descriptor(expr)
            niche = _niche(descriptor)
            eligible += 1
            entry = {
                "proposal": proposal,
                "descriptor": descriptor,
                "niche": niche,
                "relative_rmse": relative_rmse,
                "canonical_key": key,
            }
            rank_key = (relative_rmse, descriptor["size"], str(proposal.proposer_id), candidate_id)
            incumbent = archive.get(niche)
            if incumbent is None or rank_key < incumbent["rank"]:
                entry["rank"] = rank_key
                archive[niche] = entry

        elites = sorted(archive.values(), key=lambda item: item["rank"])
        selected = elites[: self._max]
        output: list[CandidateProposal] = []
        for niche_rank, entry in enumerate(selected, start=1):
            selected_proposal = cast(CandidateProposal, entry["proposal"])
            metadata = dict(selected_proposal.metadata or {})
            metadata["quality_diversity_archive"] = {
                "version": 1,
                "role": "proposal_diversity_only",
                "niche": entry["niche"],
                "descriptor": entry["descriptor"],
                "development_relative_rmse": entry["relative_rmse"],
                "niche_rank": niche_rank,
                "acceptance_authority": False,
            }
            output.append(replace(selected_proposal, metadata=metadata))

        self.last_run = {
            "status": "PROPOSALS_ONLY",
            "proposer_id": self.proposer_id,
            "received": len(proposals),
            "eligible": eligible,
            "unique_formulas": len(seen),
            "duplicate_formulas": duplicates,
            "niches": len(archive),
            "selected": len(output),
            "cap": self._max,
            "dropped": dropped[:100],
            "dropped_total": len(dropped),
            "acceptance_authority": False,
        }
        return output
