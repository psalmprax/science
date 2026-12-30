"""Experimental whole-stage numerical admissibility quarantine (audit M-24).

The in-force and frozen routes are untouched. The wrapper screens candidate
forms *after* the same constant polishing and additive basis construction as
the traced path, before its SVD. It sees only development rows. A non-finite
basis or numeric fit failure drops that candidate with provenance; a failure
outside candidate-local screening makes the experimental reading abstain.
It does not certify a law, hide trial counts, or repair malformed data.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from apedp_dyn.discovery_l2 import contrast_resolution as cr
from apedp_dyn.discovery_l2 import traced_default_route, traced_main_search, vouched_route_v2
from apedp_dyn.discovery_l2.search_trace import SearchTrace
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers.traced_composed import CompositeProposer, PolynomialLibraryProposer


class FinitePathScreen(ProposerBase):
    """Admissibility guard over the entire proposer (including polynomial library)."""

    def __init__(self, inner: ProposerBase, *, noise: str = "absolute") -> None:
        self.inner = inner
        self.noise = noise
        self.proposed = 0
        self.dropped: list[dict[str, str]] = []

    @property
    def proposer_id(self) -> str:
        return str(self.inner.proposer_id)

    @property
    def failures(self) -> list[str]:
        return list(getattr(self.inner, "failures", []) or [])

    @property
    def last_run(self) -> dict[str, Any]:
        return {
            **dict(getattr(self.inner, "last_run", {}) or {}),
            "numerical_quarantine": self.receipt(),
        }

    def receipt(self) -> dict[str, Any]:
        return {
            "raw_proposed": self.proposed,
            "dropped": [dict(x) for x in self.dropped],
            "screened_forwarded": self.proposed - len(self.dropped),
        }

    def fit_and_propose(
        self,
        train_data: Any,
        target_col: str | None = None,
        guesses: Sequence[str] | None = None,
        **options: Any,
    ) -> Sequence[CandidateProposal]:
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or "__target__"
        names = [str(c) for c in frame.columns if c != target]
        X = frame[names].to_numpy(dtype=float)
        y = frame[target].to_numpy(dtype=float)
        self.proposed = 0
        self.dropped = []
        kept = []
        for p in self.inner.fit_and_propose(frame, target_col=target, guesses=guesses, **options):
            self.proposed += 1
            why = finite_path_problem(str(p.formula), names, X, y, self.noise)
            if why:
                self.dropped.append(
                    {
                        "candidate_id": str(p.candidate_id),
                        "formula": str(p.formula)[:200],
                        "reason": why,
                    }
                )
            else:
                kept.append(p)
        return kept


def finite_path_problem(
    formula: str, names: Sequence[str], X: np.ndarray, y: np.ndarray, noise: str
) -> str:
    """Check only candidate-local numerical admissibility; return concrete reason.

    Parsing failures the path already skips are passed on unchanged. Unexpected
    implementation failures are not swallowed. Basis construction mirrors
    contrast_resolution.fitted_candidate after traced_main_search.polish.
    """
    symbols = [sp.Symbol(n) for n in names]
    known = set(symbols)
    try:
        expr = sp.sympify(formula, locals=dict(zip(names, symbols, strict=True)))
    except (sp.SympifyError, TypeError, SyntaxError):
        return ""
    if not expr.free_symbols or not expr.free_symbols <= known:
        return ""
    try:
        expr = traced_main_search.polish(expr, list(names), X, y)
        if not expr.free_symbols or not expr.free_symbols <= known:
            return ""
        funcs = [
            sp.lambdify(symbols, t.as_coeff_Mul()[1], "numpy")
            for t in sp.Add.make_args(sp.expand(expr))
        ]
        with np.errstate(all="ignore"):
            vals = [np.asarray(fn(*X.T)) for fn in funcs]
            if any(np.iscomplexobj(v) for v in vals):
                return "complex post-polish basis"
            basis = np.column_stack([np.asarray(v, dtype=float) * np.ones(len(X)) for v in vals])
        if not np.all(np.isfinite(basis)):
            return "nonfinite post-polish basis"
        with np.errstate(all="ignore"):
            cand = cr.fitted_candidate(expr, names, X, y, noise)
        if not np.all(np.isfinite(cand.coef)) or not np.all(np.isfinite(cand.dev_pred)):
            return "nonfinite post-polish fit"
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        return f"numeric post-polish failure: {type(exc).__name__}"
    return ""


def discover_law(
    X: Mapping[str, np.ndarray],
    y: np.ndarray,
    pool_X: np.ndarray,
    measure: Callable[[np.ndarray], np.ndarray],
    *,
    proposer: ProposerBase,
    noise: str = "absolute",
    seed: int = 0,
    trace: SearchTrace | None = None,
    dataset_id: str | None = None,
    split_id: str | None = None,
    dataset_version: str | None = None,
    source_revision: str | None = None,
) -> dict[str, Any]:
    """Experimental traced refined route with the full stage screened.

    The polynomial library is included exactly once inside the guarded
    composite. No external measurement is supplied to the screen. The same
    existing vouching step follows normal completion; candidate numerical
    isolation does not itself justify accepting a formula. This experimental
    wrapper currently supports table inputs without units reduction.
    """
    composed = CompositeProposer([proposer, PolynomialLibraryProposer(target_col="__target__")])
    screen = FinitePathScreen(composed, noise=noise)
    try:
        record = traced_default_route.discover_law(
            X,
            y,
            pool_X,
            measure,
            proposer=screen,
            polynomial_library=False,
            noise=noise,
            seed=seed,
            trace=trace,
            dataset_id=dataset_id,
            split_id=split_id,
            dataset_version=dataset_version,
            source_revision=source_revision,
        )
        record = vouched_route_v2.checked(record, X, y, pool_X)
        record["numerical_quarantine"] = {**screen.receipt(), "status": "completed"}
        return record
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        return {
            "route": "refined",
            "action": "widen_search",
            "law": None,
            "reported": False,
            "tentative_law": None,
            "complete": False,
            "numerical_quarantine": {
                **screen.receipt(),
                "status": "abstained on numerical failure outside screen",
                "error_type": type(exc).__name__,
            },
        }
