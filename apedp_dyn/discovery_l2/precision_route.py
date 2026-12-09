"""Which way a table of one input should be read, by how precise its rows are.

Status: experimental

**Not in force.** Nothing calls it but its tests; the route in force is unchanged (AGENTS.md 1.5).

**Why.** The differential-form proposer (``proposers/differential_form.py``) reads a
law of one input by linear algebra: on precise rows it names the law in one pass,
and on noisy rows only the family, if that. Symbolic search is the opposite: slow,
and robust to noise. A route that knows how precise its rows are can spend its time
accordingly. This module only says which reading the rows' precision suggests; the
readings themselves, and every judgement of what they propose, stay where they are.

* ``exact``: the noise is at most ``EXACT_SHARE`` of the target's spread (precise
  measurements, simulations). Read the rows with the differential-form proposer
  first; its exact proposals go to confirmation like any other.
* ``ranked``: at most ``RANKED_SHARE``. Put the differential-form proposer's families
  beside the search; they cost about half a second per table.
* ``search``: noisier rows. The search alone.

**The two shares** are development settings, read off ``scripts/study_differential_form.py``
(9 December 2026; the builder's own laws, not a blind test). At noise 0.1 % of the
spread the proposer's first proposal had the law's form in 57 of 65 tables and its
exact flag was right every time it was raised (48 tables); at 1 %, 51 of 65 and
20 of 20; at 5 %, 42 of 65 and 6 of 7. ``RANKED_SHARE`` is the noisiest level at
which every flag raised was right; nothing between 1 % and 5 % was measured. The
shares are not thresholds of any check: nothing is accepted or refused by them.

**The noise** is estimated from the rows themselves (the median of three-point
pseudo-residuals, ``differential_form.noise_level``, on the rows the proposer would
read) unless the caller knows the precision of each row. Curvature spread over the
range counts as noise, so a law sampled too sparsely for its wiggles looks noisier
than it is and is sent to a slower reading. Curvature in a few places, or a jump,
does not count (the median ignores it): such rows can be sent to the exact reading,
where the proposer's flag is then stricter, not looser.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from apedp_dyn.proposers.differential_form import prepare

EXACT_SHARE = 1e-3       #: noise at most this share of the spread: read by the differential form first
RANKED_SHARE = 1e-2      #: at most this share: its families beside the search
ROUTES = ("exact", "ranked", "search")


@dataclass(frozen=True)
class RouteChoice:
    route: str               #: one of ``ROUTES``
    noise_share: float       #: the rows' noise as a share of the target's spread
    reason: str


def noise_share(x: np.ndarray, y: np.ndarray, precision: float | None = None) -> float:
    """The noise of the rows the proposer would read (``precision`` if given), as a share of the target's spread.

    The same rows as the proposer's (``differential_form.prepare``: finite, at most its number of rows); inf when
    there are none to read, the target is constant, or the values are not numbers.
    """
    try:
        rows, _why_not = prepare(np.asarray(x, dtype=float), np.asarray(y, dtype=float), precision)
    except (TypeError, ValueError):
        return float("inf")
    return rows.sigma if rows is not None else float("inf")


def choose(x: np.ndarray, y: np.ndarray, precision: float | None = None) -> RouteChoice:
    """The reading the rows' precision suggests for a table of one input."""
    share = noise_share(x, y, precision)
    where = "given precision" if precision is not None else "estimated from the rows"
    if share <= EXACT_SHARE:
        return RouteChoice("exact", share, f"noise {share:.2g} of the spread ({where}): precise enough for an exact equation")
    if share <= RANKED_SHARE:
        return RouteChoice("ranked", share, f"noise {share:.2g} of the spread ({where}): families beside the search")
    return RouteChoice("search", share, f"noise {share:.2g} of the spread ({where}): the search alone")
