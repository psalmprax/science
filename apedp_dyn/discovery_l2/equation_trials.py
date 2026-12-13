"""Experimental charge for declared equation searches, independent of strategy DSR."""

from __future__ import annotations

from collections import Counter

from apedp_referee.trial_ledger import CandidateTrialLedger


def equation_trial_count(ledger: CandidateTrialLedger) -> int:
    """For a ledger snapshot count recorded attempts or the largest cumulative pool per search, whichever is larger."""
    recorded: Counter[str] = Counter()
    pools: Counter[str] = Counter()
    for trial in ledger.get_records():
        if trial.strategy_archetype.strip().lower() != "equation_discovery":
            continue
        group, pool = ledger._search_group_and_pool(trial)
        recorded[group] += 1
        pools[group] = max(pools[group], pool)
    return sum((recorded | pools).values())
