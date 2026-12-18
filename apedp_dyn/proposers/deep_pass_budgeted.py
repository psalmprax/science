"""The deeper first pass with a time budget: it stops when its seconds are spent and proposes what it has.

Status: experimental

**Not in force. Development only: nothing here has been tested blind.**

**Why (an outside review of 28 November 2026, checked in
``docs/OUTSIDE_REVIEW_OF_THE_SEARCH_2026-11-28.md``, claim 1).**
``proposers/deep_pass.DeepPassProposer`` is one of the four searches of the
stage in force. The other three are PySR searches with a wall-clock budget; this
one has none. It fits every expression up to its depth, and if none of them left
clean residuals it runs the exhaustive search over all of them a second time.
On tables of three inputs the readings that asked for 30 seconds a search took
101 to 348 seconds, and the stage waits for its slowest member.

**What.** The same pass (``confirmed_stop.search_confirmed``'s loop, with the
size prior, the same fit, the same residual check and the same early stop), and
three differences:

1. it stops when ``seconds`` have passed since it was called, the listing of the
   expressions included, and proposes the best it has by then, or nothing;
2. it passes over the expressions the route's own first pass already fits (up to
   six nodes, five with more than five inputs), so its seconds go to the deeper
   ones;
3. where no expression left clean residuals, the frozen pass runs the exhaustive
   search over all of them a second time and proposes its best. This one keeps
   the best by description length as it goes and proposes that, so nothing is
   fitted twice. (On rows without noise the residuals are rounding error, and
   whether the check passes them depends on the NumPy in use: with one version
   it passed nothing and with another it passed the law. Where it passes
   nothing, that second search is how the frozen pass finds an exact law; here
   it is found the first time round either way.)

**What a budget costs.** Listing the expressions takes 7 to 16 seconds for two or
three inputs on one core before a single one is fitted, and about twelve
thousand are fitted in a second. Thirty seconds hold the whole pass for two
inputs (190,898 deeper expressions) and under half of it for three (441,016).
Which expressions fall inside the budget is their order in the listing, which
among expressions of one size means nothing. So with three inputs a short budget
makes this a draw from the deeper expressions, not a pass over them.

``last_run`` says how far it got.

**Measured once, in development,** as the second search of
``discovery_l2/search_stage_repaired.py`` at 30 seconds: on tables of three
inputs the four searches then ended within 72 seconds, where the stage in force
took 181 at the median and up to 304 (``benchmarks/search_repairs/dev_run1.json``).
What the budget costs in laws by itself that run does not say.
"""
from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.discovery_l2 import exhaustive_search as es
from apedp_dyn.discovery_l2.guided_search import GuidedSearch, neighbours, residual_structure
from apedp_dyn.discovery_l2.main_search import size_prior
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers.composed import formula_proposal
from apedp_dyn.proposers.deep_pass import DEPTHS

CLOCK_EVERY = 256          #: expressions fitted between two looks at the clock
PATIENCE, FLOOR = 3.0, 300  #: the early stop of ``confirmed_stop.search_confirmed``, unchanged


def first_pass_depth(inputs: int) -> int:
    """The size up to which the route's own first pass fits every expression (``main_search.discover``)."""
    return 6 if inputs <= 5 else 5


class BudgetedDeepPass(ProposerBase):
    """The first pass's deeper expressions, for as long as the budget lasts. Proposes the law it stops on, or nothing."""

    def __init__(self, seconds: float = 30.0, depths: Mapping[int, int] | None = None, target_col: str = "target") -> None:
        self._seconds = float(seconds)
        self._depths = dict(DEPTHS if depths is None else depths)
        self._target_col = target_col
        self._guided = GuidedSearch(size_prior)
        #: what the last call did
        self.last_run: dict[str, Any] = {}

    @property
    def proposer_id(self) -> str:
        return "deep_pass_budgeted"

    def fit_and_propose(self, train_data: Any, target_col: str | None = None, guesses: Sequence[str] | None = None,
                        **kwargs: Any) -> Sequence[CandidateProposal]:
        started = time.perf_counter()
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or self._target_col
        features = [str(c) for c in frame.columns if c != target]
        depth = self._depths.get(len(features))
        if depth is None:
            self.last_run = {"ran": False, "variables": len(features), "reason": "no depth is set for this many variables"}
            return []
        X = frame[features].to_numpy(dtype=float)
        y = frame[target].to_numpy(dtype=float)
        shallow = first_pass_depth(len(features))
        nodes, nats, order = self._guided.order(X.shape[1], depth)
        listed = time.perf_counter() - started
        alphabet = X.shape[1] + len(es.UNARY) + len(es.BINARY)
        nn = neighbours(X, min(self._guided.k, len(y) - 1))
        best: es.Scored | None = None                 # the shortest description among those that left clean residuals
        fallback: es.Scored | None = None             # and among all that were fitted
        stop_after: float | None = None
        fitted = deeper = 0
        out_of_time = stopped_early = False
        for count, index in enumerate(order, start=1):
            if stop_after is not None and count > stop_after:
                stopped_early = True
                break
            node, size = nodes[int(index)]
            if size <= shallow:
                continue
            deeper += 1
            if deeper % CLOCK_EVERY == 0 and time.perf_counter() - started > self._seconds:
                out_of_time = True
                break
            column = es.evaluate(node, X)
            fit = es._fit([column], y)
            fitted += 1
            if fit is None:
                continue
            coef, rss = fit
            length = es.description_length(rss, len(y), size, 2, alphabet, float(nats[index]))
            if fallback is None or length < fallback.description_length:
                text = es.to_string(node, features)
                fallback = es.Scored(text, (text,), size, 2, rss, length, tuple(float(v) for v in coef))
            if best is not None and length >= best.description_length:
                continue
            if residual_structure(y - (coef[0] * column + coef[1]), nn) > 0.0:
                continue
            expression = es.to_string(node, features)
            best = es.Scored(expression, (expression,), size, 2, rss, length, tuple(float(v) for v in coef))
            stop_after = max(stop_after or 0.0, PATIENCE * count, count + FLOOR)
        of_depth = int(np.sum(np.fromiter((size > shallow for _node, size in nodes), dtype=bool, count=len(nodes))))
        self.last_run = {"ran": True, "variables": len(features), "depth": depth, "beyond_the_first_pass": of_depth,
                         "fitted": fitted, "out_of_time": out_of_time, "stopped_early": stopped_early,
                         "found": best is not None or fallback is not None, "clean_residuals": best is not None,
                         "seconds_listing": round(listed, 2), "seconds": round(time.perf_counter() - started, 2),
                         "budget_seconds": self._seconds}
        chosen = best if best is not None else fallback
        if chosen is None:
            return []
        return [formula_proposal(self.proposer_id, es.model_string(chosen), features, dict(self.last_run))]
