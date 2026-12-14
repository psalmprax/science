"""Experimental entry points for the frozen contrast and refined table algorithms."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import sympy as sp

from apedp_dyn.discovery_l2 import contrast_confirmation as cc
from apedp_dyn.discovery_l2 import default_route, main_search, vouched_route_v2
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers.fit_guard import FitGuardProposer


class InvalidMeasurement(RuntimeError):
    """The requested observations could not be used for confirmation."""


class _Measurements:
    def __init__(self, measure: Callable[[np.ndarray], np.ndarray]):
        self.measure = measure
        self.requested = 0
        self.design = hashlib.sha256()

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        if not len(rows):
            raise InvalidMeasurement("confirmation requires measurements")
        self.requested += len(rows)
        self.design.update(rows.tobytes())
        # Keep the caller's exceptions, including a refused holdout, intact.
        raw = self.measure(rows.copy())
        try:
            if np.ma.is_masked(raw) or np.iscomplexobj(raw):
                raise InvalidMeasurement("missing or non-real confirmation reading")
            values: np.ndarray = np.asarray(raw, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidMeasurement("invalid confirmation readings") from exc
        if values.shape != rows.shape or not np.isfinite(values).all():
            raise InvalidMeasurement("expected one finite confirmation reading per requested row")
        return values


def _objection(out: cc.ContrastResult) -> str | None:
    if out.rows_read <= 0:
        return "no confirmation measurements"
    for key in ("f", "p_value", "alpha"):
        if not np.isfinite(out.survivor_fit.get(key, np.nan)):
            return f"invalid confirmation statistic {key}"
    for decision in out.eliminated:
        if not np.isfinite(decision["disagreement_sigma"]):
            return "invalid comparison power"
        ratio = decision["log_likelihood_ratio"]
        if not np.isfinite(ratio) or ratio == 0:
            return "invalid or tied comparison"
    return None


def contrast_confirm(
    candidates: Sequence[cc.FittedCandidate],
    pool_X: np.ndarray,
    measure: Callable[[np.ndarray], np.ndarray],
    **options: Any,
) -> cc.ContrastResult:
    """Return no survivor if the evidence cannot establish one."""
    readings = _Measurements(measure)
    reason: str | None
    try:
        if not len(pool_X):
            raise InvalidMeasurement("empty confirmation pool")
        result = cc.contrast_confirm(candidates, pool_X, readings, **options)
    except InvalidMeasurement as exc:
        reason = str(exc)
    else:
        reason = _objection(result)
        if reason is None:
            return result
    return cc.ContrastResult(
        cc.NO_SURVIVOR,
        None,
        [],
        [],
        readings.requested,
        readings.design.hexdigest(),
        {"error": reason},
    )


class _Search(FitGuardProposer):
    """Track only the requested search, independently of the polynomial fallback."""

    def __init__(self, proposer: ProposerBase):
        super().__init__(proposer)
        self.ran = False
        self.usable = 0

    def fit_and_propose(
        self, train_data: Any, target_col: str | None = None, guesses: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Sequence[CandidateProposal]:
        self.ran = True
        proposals = super().fit_and_propose(train_data, target_col=target_col, guesses=guesses, **kwargs)
        symbols = {name: sp.Symbol(name) for name in train_data if name != target_col}
        known = set(symbols.values())
        for proposal in proposals:
            expr = sp.sympify(proposal.formula, locals=symbols)
            if expr.free_symbols and expr.free_symbols <= known:
                self.usable += 1
        return proposals


class _PendingTrial:
    """Commit the search trial once the evidence check has determined its status."""

    def __init__(self) -> None:
        self.fields: dict[str, Any] = {}

    def record_trial(self, **fields: Any) -> None:
        if self.fields:
            raise RuntimeError("expected one trial per refined search")
        self.fields = fields


def discover_law(
    X: Mapping[str, np.ndarray],
    Y: np.ndarray,
    pool_X: np.ndarray,
    measure: Callable[[np.ndarray], np.ndarray],
    *,
    proposer: ProposerBase | None = None,
    ledger: Any = None,
    route_name: str | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Screen a refined search before vouching. Other routes keep their own contracts."""
    chosen = route_name or default_route.default_route()
    if chosen != default_route.REFINED:
        return vouched_route_v2.discover_law(
            X, Y, pool_X, measure, proposer=proposer, ledger=ledger, route_name=chosen, **options
        )
    search = _Search(proposer) if proposer is not None else None
    readings = _Measurements(measure)
    trial = _PendingTrial()
    error = None
    try:
        record = default_route.discover_law(
            X,
            Y,
            pool_X,
            readings,
            proposer=search,
            route_name=chosen,
            ledger=trial if ledger is not None else None,
            **options,
        )
    except InvalidMeasurement as exc:
        error = str(exc)
        path = main_search.MainSearchResult(
            "invalid_evidence", None, None, rows_read=readings.requested
        )
        record = {
            "route": chosen,
            "main_search": path,
            "refined": None,
            "rounds": [],
            "units": {},
            "dropped_terms": [],
        }
    else:
        path = record["main_search"]
        if path.contrast is not None:
            error = _objection(path.contrast)
        if record.get("reported") and not readings.requested:
            error = "no confirmation measurements"

    failures = list(record.get("proposer_failures", []))
    if search is not None:
        failures.extend(search.failures)
    failures = list(dict.fromkeys(failures))
    record["proposer_failures"] = failures
    record["search_proposals"] = search.usable if search is not None else 0
    if error is not None:
        record.update(
            action="invalid_evidence",
            complete=False,
            reported=False,
            law=None,
            tentative_law=None,
            law_as_confirmed=None,
            tentative_reason=error,
            error=error,
            refined=None,
            main_search=replace(
                path, action="invalid_evidence", law=None, found_by=None, contrast=None, adequacy={}
            ),
        )
    elif search is not None and (failures or not search.usable):
        reason = default_route.NO_SEARCH_STAGE
        if failures:
            reason = "search failed"
        elif search.ran:
            reason = "search returned no usable proposals"
        tentative = record.get("law") or record.get("tentative_law")
        path = replace(path, action="incomplete_search", law=None, found_by=None)
        record.update(
            action="incomplete_search",
            complete=False,
            reported=False,
            law=None,
            law_as_confirmed=tentative,
            tentative_law=tentative,
            tentative_reason=reason,
            main_search=path,
            refined=replace(
                record["refined"],
                action="incomplete_search",
                law=None,
                tentative_law=tentative,
                path=path,
            )
            if record.get("refined") is not None
            else None,
        )

    checked = vouched_route_v2.checked(record, X, Y, pool_X)
    checked["evidence_checks_status"] = "experimental"
    if ledger is not None:
        if trial.fields:
            fields = trial.fields
        else:
            # The frozen search exits before journal creation on bad measurements.
            fields = {
                "candidate_id": f"{options.get('search_id')}:none",
                "proposer_id": main_search.PROPOSER_ID,
                "formula": "",
                "strategy_archetype": "equation_discovery",
                "in_sample_sharpe": 0.0,
                "selection_statistic": float("nan"),
                "n_bars": len(Y),
                "metadata": {
                    "search_id": options.get("search_id"),
                    "selection_pool_complete": False,
                },
            }
        fields["metadata"].update(
            selection_metric="contrast_confirmation",
            rows_read=readings.requested,
            design_sha256=readings.design.hexdigest(),
            search_proposals=record["search_proposals"],
            proposer_failures=failures,
            reported=checked["reported"],
            evidence_error=error,
        )
        action = checked["action"]
        fields["status"] = (
            action
            if checked["reported"] or action in ("incomplete_search", "invalid_evidence")
            else "not_reported"
        )
        ledger.record_trial(**fields)
    return checked
