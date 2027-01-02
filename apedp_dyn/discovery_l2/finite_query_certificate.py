"""Finite minimax identifiability diagnostic; never a production discovery gate.

A response for each (query,hypothesis) is a closed rational interval. For an
adversarially selected reading, an exact finite arrangement of its interval
endpoints determines the hypotheses still possible. The minimax recurrence
computes the least worst-case number of distinct queries needed to identify
one hypothesis. Results apply only to the supplied finite query/hypothesis
set and bounded error model, not to arbitrary continuous experiments.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import pairwise

Interval = tuple[Fraction,Fraction]


@dataclass(frozen=True)
class QueryCertificate:
    hypotheses: int
    queries: int
    worst_case: int | None
    first_query: int | None
    visited_states: int
    guaranteed_within_4: bool
    guaranteed_within_8: bool
    guaranteed_within_12: bool


def outcome_masks(intervals: Sequence[Interval]) -> tuple[int,...]:
    """All nonempty closed-interval survivor masks, including exact endpoint ties."""
    if not intervals or any(not isinstance(a,Fraction) or not isinstance(b,Fraction) or a>b for a,b in intervals):
        raise ValueError("nonempty ordered rational intervals required")
    boundaries=sorted({v for pair in intervals for v in pair})
    samples=boundaries+[(a+b)/2 for a,b in pairwise(boundaries)]
    masks={sum(1<<j for j,(a,b) in enumerate(intervals) if a<=v<=b) for v in samples}
    return tuple(sorted(m for m in masks if m))


def minimax_certificate(queries: Sequence[Sequence[Interval]]) -> QueryCertificate:
    """Exact minimax number with adversarial bounded intervals (None if unidentifiable)."""
    if not queries or len(queries)>32:
        raise ValueError("one to 32 finite queries required")
    n=len(queries[0])
    if not 1<=n<=16 or any(len(q)!=n for q in queries):
        raise ValueError("one to 16 identical hypothesis columns required")
    masks=tuple(outcome_masks(q) for q in queries)
    full=(1<<n)-1

    @cache
    def solve(state: int) -> tuple[int|None,int|None]:
        if state.bit_count()<=1:
            return 0,None
        best: int|None=None
        first: int|None=None
        for j,outcomes in enumerate(masks):
            children={state&m for m in outcomes if state&m}
            # If an adversary can preserve the entire state, this query
            # cannot improve the minimax bound. A repeated query also
            # cannot shrink a state already compatible with one reading.
            if state in children:
                continue
            costs=[solve(child)[0] for child in children]
            if any(cost is None for cost in costs):
                continue
            candidate=1+max(cost for cost in costs if cost is not None)
            if best is None or candidate<best:
                best,first=candidate,j
        return best,first

    depth,first=solve(full)
    return QueryCertificate(n,len(queries),depth,first,solve.cache_info().currsize,
                            depth is not None and depth<=4,
                            depth is not None and depth<=8,
                            depth is not None and depth<=12)
