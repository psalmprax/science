import json

from apedp_dyn.discovery_l2.search_cartography import map_search
from test_historical_candidate_pool_replay import _write_complete_batch_trace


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
