"""Experimental: reserve independent head-only measurements after learning/selection.

This is an opt-in comparison arm, not a default route or a promotion. It uses
existing contrast_beyond pinning, noise tolerances, refit, disagreement and
nonvalue checks. A split can select a contender or a learn reading can alter its
constants; neither counts as an independent confirmation. Require the existing
MEASUREMENTS count of sharp head-only confirmations at distinct unseen rows.
No benchmark truth or verdict is consumed here. The caller supplies the
measurement source and explicit budget; no canonical specs are changed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from apedp_dyn.discovery_l2 import contrast_beyond as cb

# Experimental budget comparison, not a changed governance threshold.
EXTENDED_BUDGET = cb.HYBRID_MEASUREMENTS + cb.MEASUREMENTS


def _head_only_row(head: cb._Contender, run: cb._Run) -> tuple[int | None, str]:
    """Independent geometric challenge of the already selected head.

    No rival predictions or unmeasured answers are consulted. If the head
    claims non-value, check that explicitly. Otherwise restrict to sharp,
    genuinely outside, unseen rows and prefer extremal/diverse points.
    """
    beyond = cb.outside(run.pool, run.ranges)
    outer = beyond.max(axis=1) > 0
    silent = np.flatnonzero(~head.valued & outer & ~run.barred)
    if len(silent) and id(head) not in run.borne_out:
        return cb._furthest_outside(silent, beyond), "no value"
    rows = np.flatnonzero(head.sharp & outer & ~run.barred)
    if not len(rows):
        return None, "check"
    checked = run.checked.get(id(head), [])
    if not checked:
        return cb._furthest_outside(rows, beyond), "check"
    widths = np.array([high - low for low, high in run.ranges], dtype=float)
    apart = np.min(
        np.stack(
            [np.linalg.norm((run.pool[rows] - run.pool[r]) / widths, axis=1) for r in run.rows]
        ),
        axis=0,
    )
    return int(rows[int(np.argmax(apart))]), "check"


def _sharp_checks(run: cb._Run, head: cb._Contender) -> int:
    return sum(bool(head.sharp[r]) for r in run.checked.get(id(head), []))


def hybrid_multi_confirm(
    candidates: Sequence[Mapping[str, Any]],
    names: Sequence[str],
    X: np.ndarray,
    y: np.ndarray,
    ranges: Sequence[tuple[float, float]],
    measure: Callable[[np.ndarray], float | None],
    *,
    incumbent: Mapping[str, Any] | None = None,
    measurements: int = EXTENDED_BUDGET,
    seed: int = 0,
) -> cb.Outcome:
    """Learn, select and reserve two independent confirmation rows; fail closed.

    The report, once refitted during learning, is never refitted with a
    confirmation reading. A challenger-selected split never counts as a check.
    This arm can abstain more than H4 and is not certified for promotion.
    """
    if type(measurements) is not int or measurements < 0:
        raise ValueError("a nonnegative integer measurement budget is required")
    X, y, size = cb._table(names, X, y, ranges)
    pool = cb.pool_rows(ranges, seed)
    built, leader = cb._contenders(candidates, incumbent, names, X, pool, size)
    if not built:
        return cb.Outcome(None, "no contender", (), 0, 0, 0)
    noise = min(c.error for c in built) * size
    run = cb._Run([c for c in built if c.pinned], pool, ranges, noise, measure, measurements)
    pinned = len(run.alive)

    def outcome(report: Mapping[str, Any] | None, verdict: str, confirmed: int) -> cb.Outcome:
        return cb.Outcome(report, verdict, tuple(run.asked), len(built), pinned, confirmed)

    # Learn only on the originally reported form and reserve all independent checks.
    read: list[np.ndarray] = []
    values: list[float] = []
    while (
        leader is not None
        and not leader.pinned
        and len(read) < cb.LEARN
        and run.left > cb.MEASUREMENTS
    ):
        row = cb._least_sure_row(leader, pool, ranges, run.barred)
        value = None if row is None else run.ask(row, "learn")
        if row is None or value is None:
            break
        read.append(pool[row])
        values.append(value)
        again = cb._refitted(leader, names, X, y, np.array(read), values, pool, size)
        if again is None:
            break
        leader = again
    if leader is not None and read and leader.pinned:
        run.alive.append(leader)

    # Select before testing. A split only uses the budget not currently reserved
    # for the leader; if selection changes later, the new leader needs its own checks.
    while run.left > 0 and run.alive:
        head = min(run.alive, key=lambda c: c.bits)
        need = max(0, cb.MEASUREMENTS - _sharp_checks(run, head))
        if run.left > need:
            split = cb._splitting_row(run.alive, noise, run.barred)
            if split is not None:
                run.ask(split, "split")
                continue
        row, why = _head_only_row(head, run)
        if row is None:
            break
        run.ask(row, why, head)
    confirmed = [
        c
        for c in run.alive
        if run.confirmed(c, fresh=True) and _sharp_checks(run, c) >= cb.MEASUREMENTS
    ]
    if not confirmed:
        if not run.alive:
            return outcome(
                None,
                "refuted"
                if any(a.alive_before > a.alive_after for a in run.asked)
                else "not pinned",
                0,
            )
        return outcome(None, "not independently confirmed", 0)
    best = min(confirmed, key=lambda c: c.bits)
    if not all(cb._agree(best, other) for other in run.alive if other is not best):
        return outcome(None, "still ambiguous", len(confirmed))
    return outcome(best.record, "confirmed", len(confirmed))
