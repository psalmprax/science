"""A stage's proposals with copies taken out: two that come to the same fit are counted once.

Status: experimental

**Not in force. Development only: nothing here has been tested blind.**

**Why (an outside review of 28 November 2026, checked in
``docs/OUTSIDE_REVIEW_OF_THE_SEARCH_2026-11-28.md``, claim 2).** The four
searches hand over their best proposals in turn, and the stage keeps ten. Two
proposals are told apart by their text. But several searches find the same law
with constants that differ in the last digits, and the path refits every
constant anyway: after its own refit they are one candidate, and they took two
or three of the ten places. On the recorded run of the four searches
(PREREG-PORTFOLIO-SEARCH-2026-11) two candidates of one shape were among the
path's candidates in 85 runs of 266.

**What.** ``OneOfEachFit`` wraps a stage that is asked for more proposals than
the path will be given. Each proposal is read as the path reads it (parsed, its
constants refitted by ``main_search.polish``, fitted with one coefficient for
each additive term by ``contrast_resolution.fitted_candidate``, under the
path's noise model). Two proposals whose fitted values on the rows differ by
less than the path's own numerical floor (``main_search.NUMERIC_FLOOR``,
relative to the size of the target) are the same candidate to the path. One is
kept, in the earlier one's place: the shorter of the two by the path's measure
of length, because the path takes the shortest of the laws it cannot tell
apart. Then the first ``keep`` are handed on.

Two proposals of one shape whose constants were refitted to different values are
different candidates and both stay: the test is the fit, not the text.

**What it does not do.** A proposal the path will not fit (text it cannot parse,
a constant, a formula in unknown names, a fit that raises or is not finite) is
handed on untouched and is nobody's copy. It decides nothing about any law.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from apedp_dyn.discovery_l2 import contrast_resolution as cr
from apedp_dyn.discovery_l2 import main_search
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase


def path_fit(formula: str, names: Sequence[str], X: np.ndarray, y: np.ndarray, noise: str) -> tuple[np.ndarray, int] | None:
    """The values the path's own fit of this proposal takes on the rows, and its length. None if the path will not fit it."""
    known = {sp.Symbol(name) for name in names}
    try:
        parsed = sp.sympify(formula, locals={name: sp.Symbol(name) for name in names})
        if not parsed.free_symbols or not parsed.free_symbols <= known:
            return None
        parsed = main_search.polish(parsed, list(names), X, y)
        with np.errstate(all="ignore"):
            fitted = cr.fitted_candidate(parsed, names, X, y, noise)
        values = np.asarray(fitted.dev_pred, dtype=float)
        if not (np.all(np.isfinite(fitted.coef)) and np.all(np.isfinite(values))):
            return None
        return values, int(sp.count_ops(parsed)) + len(parsed.atoms(sp.Float))
    except Exception:  # noqa: BLE001 - whatever stops the path's reading here leaves the proposal to the path
        return None


class OneOfEachFit(ProposerBase):
    """A search stage in which proposals that come to the same fit take one place."""

    def __init__(self, inner: ProposerBase, keep: int | None = None, noise: str = "relative", target_col: str = "__target__") -> None:
        self._inner = inner
        self._keep = keep
        self._noise = noise
        self._target_col = target_col
        #: (the proposal taken out, the proposal kept in its stead) for the last call
        self.copies: list[tuple[str, str]] = []
        self.proposed = 0
        self.handed_on = 0

    @property
    def proposer_id(self) -> str:
        return str(self._inner.proposer_id)

    @property
    def failures(self) -> list[str]:
        """The wrapped stage's own failures, if it records any."""
        return list(getattr(self._inner, "failures", []) or [])

    @property
    def dropped(self) -> list[tuple[str, str]]:
        """What a fit guard inside this stage dropped in the last call, if there is one."""
        return list(getattr(self._inner, "dropped", []) or [])

    @property
    def last_run(self) -> dict[str, Any]:
        return {**dict(getattr(self._inner, "last_run", {}) or {}), "one_of_each_fit": self.report()}

    def report(self) -> dict[str, Any]:
        """What the last call did."""
        return {"proposed": self.proposed, "handed_on": self.handed_on,
                "copies": [{"taken_out": gone[:200], "kept": kept[:200]} for gone, kept in self.copies]}

    def fit_and_propose(self, train_data: Any, target_col: str | None = None, guesses: Sequence[str] | None = None,
                        **kwargs: Any) -> Sequence[CandidateProposal]:
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or self._target_col
        names = [str(column) for column in frame.columns if column != target]
        X = frame[names].to_numpy(dtype=float)
        y = frame[target].to_numpy(dtype=float)
        floor = main_search.NUMERIC_FLOOR * max(float(np.sqrt(np.mean(y ** 2))), 1e-300)
        self.copies, self.proposed, self.handed_on = [], 0, 0
        kept: list[CandidateProposal] = []
        fits: list[tuple[np.ndarray, int] | None] = []
        for proposal in self._inner.fit_and_propose(frame, target_col=target, guesses=guesses, **kwargs):
            self.proposed += 1
            fit = path_fit(str(proposal.formula), names, X, y, self._noise)
            twin = None
            if fit is not None:
                twin = next((k for k, other in enumerate(fits)
                             if other is not None and float(np.sqrt(np.mean((other[0] - fit[0]) ** 2))) < floor), None)
            if twin is None:
                kept.append(proposal)
                fits.append(fit)
                continue
            earlier = fits[twin]
            if earlier is not None and fit is not None and fit[1] < earlier[1]:        # the shorter text stands for both
                self.copies.append((str(kept[twin].formula), str(proposal.formula)))
                kept[twin], fits[twin] = proposal, fit
            else:
                self.copies.append((str(proposal.formula), str(kept[twin].formula)))
        handed = kept if self._keep is None else kept[: self._keep]
        self.handed_on = len(handed)
        return handed
