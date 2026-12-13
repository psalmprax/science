import json

from apedp_dyn.discovery_l2.search_cartography import map_search
from tests.test_historical_candidate_pool_replay import _write_complete_batch_trace


def test_observed_pool_is_not_global_coverage(tmp_path):
    path = tmp_path / "trace.jsonl"
    _write_complete_batch_trace(path, "a" * 40)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    result = map_search(iter(events))
    assert result["audit_status"] == "VALID_COMPLETE"
    assert result["counts_by_proposer"]["fixture"] == {"POOL_SELECTED": 1}
    assert result["coverage_fraction"] is None
    assert result["unobserved_space"] == "UNKNOWN"
    events[0]["row_count"] = 999
    invalid = map_search(events)
    assert invalid["audit_status"] == "INVALID"
    assert invalid["candidates"] == []


def test_empty_trace_does_not_claim_coverage():
    result = map_search([])
    assert result["audit_status"] == "INVALID"
    assert result["coverage_fraction"] is None
    assert result["counts_by_proposer"] == {}


def test_diagnostics_do_not_infer_causes_or_gain(monkeypatch):
    from apedp_dyn.discovery_l2 import search_cartography as module

    monkeypatch.setattr(module, "map_search", lambda events: {
        "audit_status": "VALID_COMPLETE", "run_id": "fixture",
        "candidates": [
            {"proposer_id": "p", "source_candidate_id": "b", "status": "FIT_FAILED"},
            {"proposer_id": "p", "source_candidate_id": "a", "status": "FIT_FAILED"},
            {"proposer_id": "p", "source_candidate_id": "c", "status": "POOL_SELECTED"},
        ],
    })
    result = module.diagnostic_experiments([])
    assert result["experiments"] == [{
        "proposer_id": "p", "diagnostic": "CHECK_NUMERICAL_CONDITIONING",
        "source_candidate_ids": ["a", "b"], "status": "UNTESTED",
        "causal_claim": None, "expected_gain": None,
    }]
    assert result["unobserved_space"] == "UNKNOWN"


def test_invalid_trace_yields_no_diagnostics():
    from apedp_dyn.discovery_l2.search_cartography import diagnostic_experiments

    assert diagnostic_experiments([])["experiments"] == []
