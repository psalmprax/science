"""Dated predictions: fixed before the data, one outcome each, misses kept, the chain breaks if anything is edited."""
from __future__ import annotations

import json
from datetime import date

import pytest

from apedp_dyn.epistemic.prediction_ledger import LedgerError, PredictionLedger, TrackRecord

D = date(2026, 11, 20)
SHA = "ab" * 32


def _claim(ledger, claim_id="c1", **over):
    args = {"law": "y = 2*x", "predicts": "next month's y from x", "data_source": "https://example.org/series",
            "score": "relative RMSE on the new rows", "direction": "at_most", "bound": 0.1,
            "stated_on": D, "due": date(2026, 12, 20)}
    return ledger.claim(claim_id, **{**args, **over})


def test_a_claim_and_its_outcome_are_recorded_and_the_verdict_comes_from_the_bound(tmp_path):
    ledger = PredictionLedger(tmp_path / "p.jsonl")
    _claim(ledger)
    assert ledger.resolve("c1", observed=0.04, data_sha256=SHA, recorded_on=date(2026, 12, 21))["held"] is True
    _claim(ledger, "c2", direction="at_least", bound=0.5)
    assert ledger.resolve("c2", observed=0.2, data_sha256=SHA, recorded_on=date(2026, 12, 20))["held"] is False
    assert ledger.verify() == 4
    assert ledger.track_record(date(2027, 1, 1)) == TrackRecord(claims=2, held=1, missed=1, pending=0, overdue=0)


def test_an_outcome_cannot_come_before_the_due_date_or_twice_or_without_a_claim(tmp_path):
    ledger = PredictionLedger(tmp_path / "p.jsonl")
    _claim(ledger)
    with pytest.raises(LedgerError, match="due"):
        ledger.resolve("c1", observed=0.0, data_sha256=SHA, recorded_on=date(2026, 12, 19))
    with pytest.raises(LedgerError, match="no claim"):
        ledger.resolve("zz", observed=0.0, data_sha256=SHA, recorded_on=date(2027, 1, 1))
    with pytest.raises(LedgerError, match="SHA-256"):
        ledger.resolve("c1", observed=0.0, data_sha256="abc", recorded_on=date(2027, 1, 1))
    ledger.resolve("c1", observed=0.5, data_sha256=SHA, recorded_on=date(2027, 1, 1))
    with pytest.raises(LedgerError, match="already has its outcome"):
        ledger.resolve("c1", observed=0.0, data_sha256=SHA, recorded_on=date(2027, 1, 2))


def test_a_claim_cannot_be_restated_or_be_due_the_day_it_is_made_or_leave_its_terms_blank(tmp_path):
    ledger = PredictionLedger(tmp_path / "p.jsonl")
    _claim(ledger)
    with pytest.raises(LedgerError, match="cannot be restated"):
        _claim(ledger, bound=10.0)
    with pytest.raises(LedgerError, match="due after"):
        _claim(ledger, "c2", due=D)
    with pytest.raises(LedgerError, match="names its law"):
        _claim(ledger, "c3", score=" ")
    with pytest.raises(LedgerError, match="direction"):
        _claim(ledger, "c4", direction="roughly")


def test_an_unresolved_claim_past_its_date_is_overdue_not_forgotten(tmp_path):
    ledger = PredictionLedger(tmp_path / "p.jsonl")
    _claim(ledger)
    _claim(ledger, "c2", due=date(2027, 6, 1))
    assert ledger.track_record(date(2027, 1, 1)) == TrackRecord(claims=2, held=0, missed=0, pending=1, overdue=1)


@pytest.mark.parametrize("edit", ["bound", "delete", "verdict"])
def test_editing_or_removing_an_entry_breaks_the_chain(tmp_path, edit):
    path = tmp_path / "p.jsonl"
    ledger = PredictionLedger(path)
    _claim(ledger)
    _claim(ledger, "c2")
    ledger.resolve("c1", observed=0.5, data_sha256=SHA, recorded_on=date(2027, 1, 1))
    lines = path.read_text().splitlines()
    if edit == "delete":
        lines = lines[1:]
    else:
        index, key, value = (0, "bound", 9.0) if edit == "bound" else (2, "held", True)
        entry = json.loads(lines[index])
        entry[key] = value
        lines[index] = json.dumps(entry, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(LedgerError):
        ledger.verify()
    with pytest.raises(LedgerError):
        _claim(ledger, "c9")  # nothing is appended to a ledger that does not verify


def test_open_closed_two_sided_and_interval_verdict_directions(tmp_path):
    ledger = PredictionLedger(tmp_path / "intervals.jsonl")
    # Open scalar directions: above / below / strictly_between
    _claim(ledger, "above_hit", direction="above", bound=0.0)
    _claim(ledger, "above_edge", direction="above", bound=0.0)
    _claim(ledger, "below_hit", direction="below", bound=0.0)
    _claim(ledger, "between_edge", direction="between", bound=[2.72, 3.13])
    _claim(ledger, "strict_between_edge", direction="strictly_between", bound=[2.0, 5.0])
    _claim(ledger, "strict_between_hit", direction="strictly_between", bound=[2.0, 5.0])
    # Interval-verdict directions: open/closed survival, outside (failure), overlaps (not rejected)
    _claim(ledger, "tail_survives", direction="interval_strictly_within", bound=[2.0, 5.0])
    _claim(ledger, "tail_edge_miss", direction="interval_strictly_within", bound=[2.0, 5.0])
    _claim(ledger, "cubic_closed", direction="interval_within", bound=[2.72, 3.13])
    _claim(ledger, "vol_open_upper", direction="interval_strictly_within", bound=[0.0, None])
    _claim(ledger, "lev_open_lower", direction="interval_strictly_within", bound=[None, 0.0])
    _claim(ledger, "mom_fails", direction="interval_outside", bound=[0.0, None])
    _claim(ledger, "rand_not_rejected", direction="interval_overlaps", bound=[1.0, 1.0])
    _claim(ledger, "ind_fails", direction="interval_outside", bound=[0.0, 0.0])

    due = date(2027, 1, 1)
    assert ledger.resolve("above_hit", observed=0.01, data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("above_edge", observed=0.0, data_sha256=SHA, recorded_on=due)["held"] is False
    assert ledger.resolve("below_hit", observed=-0.01, data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("between_edge", observed=2.72, data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("strict_between_edge", observed=2.0, data_sha256=SHA, recorded_on=due)["held"] is False
    assert ledger.resolve("strict_between_hit", observed=2.681, data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("tail_survives", observed=[2.171, 3.399], data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("tail_edge_miss", observed=[2.0, 3.399], data_sha256=SHA, recorded_on=due)["held"] is False
    assert ledger.resolve("cubic_closed", observed=[2.72, 3.13], data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("vol_open_upper", observed=[0.308, 0.383], data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("lev_open_lower", observed=[-0.05, -0.01], data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("mom_fails", observed=[-0.079, -0.020], data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("rand_not_rejected", observed=[0.802, 1.035], data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.resolve("ind_fails", observed=[0.095, 0.237], data_sha256=SHA, recorded_on=due)["held"] is True
    assert ledger.verify() == 28


def test_invalid_bounds_observations_and_rehashed_tampering_are_refused(tmp_path):
    path = tmp_path / "strict.jsonl"
    ledger = PredictionLedger(path)
    with pytest.raises(LedgerError, match="finite"):
        _claim(ledger, "b_nan", bound=float("nan"))
    with pytest.raises(LedgerError, match="finite"):
        _claim(ledger, "b_bool", bound=True)
    with pytest.raises(LedgerError, match="low < high"):
        _claim(ledger, "b_eq", direction="strictly_between", bound=[2.0, 2.0])
    with pytest.raises(LedgerError, match="at least one finite"):
        _claim(ledger, "b_inf", direction="interval_within", bound=[None, None])
    with pytest.raises(LedgerError, match="non-degenerate"):
        _claim(ledger, "b_pt", direction="interval_within", bound=[1.0, 1.0])

    _claim(ledger, "iv", direction="interval_strictly_within", bound=[2.0, 5.0])
    with pytest.raises(LedgerError, match="two-element"):
        ledger.resolve("iv", observed=2.5, data_sha256=SHA, recorded_on=date(2027, 1, 1))
    with pytest.raises(LedgerError, match="low <= high"):
        ledger.resolve("iv", observed=[4.0, 3.0], data_sha256=SHA, recorded_on=date(2027, 1, 1))
    with pytest.raises(LedgerError, match="SHA-256"):
        ledger.resolve("iv", observed=[2.2, 3.4], data_sha256="z" * 64, recorded_on=date(2027, 1, 1))

    # Even a re-hashed ledger with an unknown kind or non-bool held fails verify() and blocks resolve().
    from apedp_dyn.epistemic.prediction_ledger import _digest

    bad_claim = json.loads(path.read_text().splitlines()[0])
    bad_outcome = {
        "kind": "outcome", "claim_id": "iv", "observed": [2.2, 3.4], "held": 1,
        "data_sha256": SHA, "recorded_on": "2027-01-01", "note": "", "previous": bad_claim["sha256"],
    }
    bad_outcome["sha256"] = _digest(bad_outcome)
    path.write_text(json.dumps(bad_claim, sort_keys=True) + "\n" + json.dumps(bad_outcome, sort_keys=True) + "\n")
    with pytest.raises(LedgerError, match="boolean"):
        ledger.verify()
    with pytest.raises(LedgerError, match="boolean"):
        ledger.resolve("iv", observed=[2.2, 3.4], data_sha256=SHA, recorded_on=date(2027, 1, 1))
