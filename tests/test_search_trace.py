"""Tests for observation-safe search trace persistence."""
from __future__ import annotations

import json

import pytest

from apedp_dyn.discovery_l2.search_trace import SearchTrace


def test_trace_sequences_events_and_appends_jsonl(tmp_path):
    path = tmp_path / "nested" / "search.jsonl"
    trace = SearchTrace(path, run_id="run-001")

    trace.emit("run_started", row_count=100, input_count=3, seed=7)
    trace.emit("candidate_received", proposer_id="test", candidate_id="c-1", formula="x0 + x1")

    assert [event["sequence"] for event in trace.events] == [0, 1]
    assert all(event["run_id"] == "run-001" for event in trace.events)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records == trace.events
    assert records[1]["formula"] == "x0 + x1"


def test_trace_rejects_raw_observation_fields_at_any_depth():
    trace = SearchTrace()

    with pytest.raises(ValueError, match="raw observation"):
        trace.emit("bad", context={"candidate": "x0", "target_values": [1.0, 2.0]})

    assert trace.events == []


def test_trace_rejects_non_json_and_non_finite_values_without_advancing_sequence():
    trace = SearchTrace()

    with pytest.raises(ValueError, match="JSON-safe"):
        trace.emit("bad", score=float("nan"))

    trace.emit("good", score=0.25)
    assert trace.events[0]["sequence"] == 0
