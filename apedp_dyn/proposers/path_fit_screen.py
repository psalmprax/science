"""Drop a proposal that would end the reading, found by the path's own steps on the path's own rows.

Status: experimental

**Not in force. Development only: nothing here has been tested blind.** Used by
``discovery_l2/fitted_class_route.py``, which nothing calls.

**Why (audit M-24, and an outside review of 28 November 2026).** The main search
reads each proposal of the search stage in three steps: it parses it, refits its
constants (``main_search.polish``) and fits it with one coefficient for each
additive term (``contrast_resolution.fitted_candidate``). The last step is a
least-squares fit, and NumPy's raises when a term is not a finite number on some
row. The path does not catch that, so one proposal ends the whole reading. It
catches three kinds of error while parsing and no other.

``proposers/fit_guard.py`` (20 November) screens each proposal as it was
proposed. Two things got past it. The path fits the proposal *after* refitting
its constants, and a refit can move a constant to where a term is no longer
finite. And where a table has units, that guard sat inside the units reduction,
so it saw formulas in the dimensionless products and not in the table's own
columns, which is how the path fits them. Ten readings in five committed
development records ended with ``LinAlgError`` with that guard in their stage
(``benchmarks/wider_conditions/dev_run3.json``, ``dev_run4.json`` and
``dev_run5_kept_processes.json``, ``benchmarks/budget_ladder/dev_run2_cold_30.json``,
``benchmarks/family_stream/dev_run2_as_run.json``). The records keep the error
and not which step raised it, so which of the two it was is not known.

**What.** ``PathFitScreen`` wraps the whole stage the path will ask (the units
reduction included, where there is one), so it receives the rows the path fits
on and the formulas the path will read. Each proposal is put through the path's
own three steps, in the path's order, with the path's functions and its noise
model. One for which a step raises an error the path would not catch is dropped
and recorded. Every other proposal passes through unchanged and in order, the
ones the path itself passes over included (text it cannot parse, a constant, a
formula in unknown names, a fit that is not finite): the path's own handling of
those is left to the path.

Both steps are deterministic, so what the screen sees is what the path will see.

**What it does not cover.** The first pass's own law and the polynomial library
are made inside the frozen path and never pass through here. Nor do the fits made
after a law is taken, when terms the data do not notice are dropped. A reading
can still end in any of those three places; none is known to have.

**It also counts,** and does nothing about, the proposals the allowlist parser
(``apedp_dyn.safety.safe_parse_expr``) would refuse. The frozen path reads a
proposal with SymPy's ``sympify``; how often the two differ on what a search
proposes is not known, and this is where it can be seen.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from apedp_dyn import safety
from apedp_dyn.discovery_l2 import contrast_resolution as cr
from apedp_dyn.discovery_l2 import main_search
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase

#: the errors the path catches while it parses a proposal; it then counts the proposal as unparseable and goes on
CAUGHT_BY_THE_PATH = (sp.SympifyError, TypeError, SyntaxError)


def path_problem(formula: str, names: Sequence[str], X: np.ndarray, y: np.ndarray, noise: str) -> str:
    """Why ``main_search.discover`` would raise on this proposal, or ``""`` if it would not."""
    known = {sp.Symbol(name) for name in names}
    try:
        parsed = sp.sympify(formula, locals={name: sp.Symbol(name) for name in names})
        if parsed.free_symbols <= known:
            parsed = main_search.polish(parsed, list(names), X, y)
        fitted_by_the_path = bool(parsed.free_symbols) and parsed.free_symbols <= known
    except CAUGHT_BY_THE_PATH:
        return ""
    except Exception as exc:  # noqa: BLE001 - any other error here is one the path does not catch
        return f"reading it raises {type(exc).__name__}"
    if not fitted_by_the_path:
        return ""
    try:
        with np.errstate(all="ignore"):
            cr.fitted_candidate(parsed, names, X, y, noise)
    except Exception as exc:  # noqa: BLE001 - the fit raising is the thing screened for
        return f"its fit raises {type(exc).__name__}"
    return ""


def refused_by_the_allowlist(formula: str, names: Sequence[str]) -> bool:
    """Whether the allowlist parser refuses the text. Counted, and nothing more."""
    try:
        safety.safe_parse_expr(formula, {name: sp.Symbol(name) for name in names})
    except Exception:  # noqa: BLE001 - any refusal counts
        return True
    return False


class PathFitScreen(ProposerBase):
    """A search stage none of whose proposals can end the path's reading at its fit."""

    def __init__(self, inner: ProposerBase, noise: str = "relative", target_col: str = "__target__") -> None:
        self._inner = inner
        self._noise = noise
        self._target_col = target_col
        #: (formula, reason) for every proposal the last call dropped
        self.dropped: list[tuple[str, str]] = []
        self.proposed = 0
        self.outside_the_allowlist = 0

    @property
    def proposer_id(self) -> str:
        return str(self._inner.proposer_id)

    @property
    def failures(self) -> list[str]:
        """The wrapped stage's own failures, if it records any."""
        return list(getattr(self._inner, "failures", []) or [])

    @property
    def last_run(self) -> dict[str, Any]:
        return {**dict(getattr(self._inner, "last_run", {}) or {}), "path_fit_screen": self.report()}

    def report(self) -> dict[str, Any]:
        """What the last call did."""
        return {"proposed": self.proposed, "dropped": [{"formula": formula, "why": why} for formula, why in self.dropped],
                "outside_the_allowlist": self.outside_the_allowlist}

    def fit_and_propose(self, train_data: Any, target_col: str | None = None, guesses: Sequence[str] | None = None,
                        **kwargs: Any) -> Sequence[CandidateProposal]:
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or self._target_col
        names = [str(column) for column in frame.columns if column != target]
        X = frame[names].to_numpy(dtype=float)
        y = frame[target].to_numpy(dtype=float)
        self.dropped, self.proposed, self.outside_the_allowlist = [], 0, 0
        kept: list[CandidateProposal] = []
        for proposal in self._inner.fit_and_propose(frame, target_col=target, guesses=guesses, **kwargs):
            formula = str(proposal.formula)
            self.proposed += 1
            self.outside_the_allowlist += refused_by_the_allowlist(formula, names)
            why = path_problem(formula, names, X, y, self._noise)
            if why:
                self.dropped.append((formula[:200], why))
            else:
                kept.append(proposal)
        return kept
