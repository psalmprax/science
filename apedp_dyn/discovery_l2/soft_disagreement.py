"""Experimental, opt-in measurement selection; existing H4 admission is unchanged.

Status: experimental

Only an already confirmed head may spend an otherwise unused check on a
soft disagreement. No candidate is dropped except by the original reading
predicate. No threshold, budget, or confirmation condition is weakened.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from apedp_dyn.discovery_l2 import contrast_beyond as cb


def _soft_row(run: cb._Run, head: cb._Contender) -> int | None:
    if not run.confirmed(head,fresh=True):
        return None
    options=(cb.outside(run.pool,run.ranges).max(axis=1)>0)&~run.barred&head.valued
    best_score=0.0
    best_row=None
    for other in run.alive:
        if other is head or cb._agree(head,other):
            continue
        eligible=options&other.valued
        with np.errstate(all="ignore"):
            score=np.where(eligible,np.abs(head.prediction-other.prediction)/
                           (head.tolerance(run.noise)+other.tolerance(run.noise)),0)
        score=np.where(np.isfinite(score),score,0)
        if len(score):
            row=int(np.argmax(score))
            if float(score[row])>best_score:
                best_score=float(score[row])
                best_row=row
    return best_row


def hybrid_soft(
    candidates: Sequence[Mapping[str,Any]], names: Sequence[str],
    X: np.ndarray,y: np.ndarray,ranges: Sequence[tuple[float,float]],
    measure: Callable[[np.ndarray],float|None],*,incumbent: Mapping[str,Any]|None=None,
    measurements: int=cb.HYBRID_MEASUREMENTS,seed: int=0,finite_first: bool=False,
) -> cb.Outcome:
    """H4 counterpart: replace a redundant check by a soft split when safe."""
    X,y,size=cb._table(names,X,y,ranges)
    pool=cb.pool_rows(ranges,seed)
    built,leader=cb._contenders(candidates,incumbent,names,X,pool,size)
    if not built:
        return cb.Outcome(None,"no contender",(),0,0,0)
    noise=min(c.error for c in built)*size
    run=cb._Run([c for c in built if c.pinned],pool,ranges,noise,measure,measurements)
    pinned=len(run.alive)

    def outcome(report: Mapping[str,Any]|None,verdict: str,confirmed: int) -> cb.Outcome:
        return cb.Outcome(report,verdict,tuple(run.asked),len(built),pinned,confirmed)

    read: list[np.ndarray]=[]
    values: list[float]=[]
    while leader is not None and not leader.pinned and len(read)<cb.LEARN and run.left>=2:
        row=cb._least_sure_row(leader,pool,ranges,run.barred)
        value=None if row is None else run.ask(row,"learn")
        if row is None or value is None:
            break
        read.append(pool[row])
        values.append(value)
        again=cb._refitted(leader,names,X,y,np.array(read),values,pool,size)
        if again is None:
            break
        leader=again
    if leader is not None and read and leader.pinned:
        run.alive.append(leader)
    while run.left>0 and run.alive:
        head=min(run.alive,key=lambda c:c.bits)
        row=None
        if finite_first:
            all_valued=np.logical_and.reduce([c.valued for c in run.alive])
            row=cb._splitting_row(run.alive,noise,run.barred|~all_valued)
        if row is None:
            row=cb._splitting_row(run.alive,noise,run.barred)
        why="split"
        if row is None:
            row=_soft_row(run,head)
        if row is None:
            row,why=cb._checking_row(head,run.pool,run.ranges,run.barred,run.rows,
                                     id(head) in run.borne_out,
                                     any(bool(head.sharp[r]) for r in run.met.get(id(head),[])))
        if row is None:
            break
        run.ask(row,why,None if why=="split" else head)
    confirmed=[c for c in run.alive if run.confirmed(c,fresh=True)]
    if not confirmed:
        if not run.alive:
            return outcome(None,"refuted" if any(a.alive_before>a.alive_after for a in run.asked) else "not pinned",0)
        return outcome(None,"not confirmed",0)
    best=min(confirmed,key=lambda c:c.bits)
    if not all(cb._agree(best,other) for other in run.alive if other is not best):
        return outcome(None,"still ambiguous",len(confirmed))
    return outcome(best.record,"confirmed",len(confirmed))
