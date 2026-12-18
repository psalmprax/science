"""Audit-only tests for equation trial counts."""

import pytest

from apedp_dyn.discovery_l2.equation_trials import equation_trial_count
from apedp_referee.trial_ledger import CandidateTrialLedger


def _add(ledger, search, pool, kind="equation_discovery"):
    ledger.record_trial(
        candidate_id=f"{search}:{ledger.trial_count}",
        proposer_id="demo",
        formula="x",
        strategy_archetype=kind,
        in_sample_sharpe=0.0,
        n_bars=20,
        status="evaluated",
        metadata={"search_id": search, "selection_pool_size": pool},
    )


def test_equation_trials_separate_groups_and_ignore_strategy_trials(tmp_path):
    path = tmp_path / "synthetic.jsonl"
    ledger = CandidateTrialLedger(path)
    assert equation_trial_count(ledger) == 0
    _add(ledger, "a", 9, "strategy")
    _add(ledger, "a", 3)
    _add(ledger, "a", 7, "EQUATION_DISCOVERY")
    _add(ledger, "a", 5)
    _add(ledger, "b", 1)
    _add(ledger, "b", 1)
    assert equation_trial_count(ledger) == 7 + 2
    assert equation_trial_count(CandidateTrialLedger(path)) == 7 + 2


def test_invalid_equation_pool_cannot_disappear():
    ledger = CandidateTrialLedger()
    _add(ledger, "bad", 0)
    with pytest.raises(ValueError, match="selection_pool_size"):
        equation_trial_count(ledger)
