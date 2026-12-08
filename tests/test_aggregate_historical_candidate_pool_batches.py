from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "aggregate_historical_candidate_pool_batches.py"
SPEC = importlib.util.spec_from_file_location("aggregate_historical_candidate_pool_batches", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AGGREGATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AGGREGATOR)


def _case(index: int, *, pool_status: str = "RECORDED", trace_status: str = "VALID_COMPLETE"):
    unavailable = pool_status not in {"RECORDED", "RECORDED_EMPTY"}
    return {
        "population_index": index,
        "status": "REPLAYED_POOL_UNAVAILABLE" if unavailable else "REPLAYED",
        "historical_candidate_pool_status": pool_status,
        "trace_status": trace_status,
        "trace_valid": True,
        "trace_complete": trace_status == "VALID_COMPLETE",
        "attribution_category": "UNKNOWN",
        "historical_route_label": "wrong",
        "historical_candidate_labels": {"the law": 1, "wrong": 2},
        "current_replay_action": "equivalent_class",
        "current_replay_law_label": "accurate beyond its table",
        "current_replay_reported": True,
    }


def _report(shard: int, *, sample_size: int = 4, cases=None, source_revision: str = "b" * 40):
    indices = list(range(shard, sample_size, 2))
    case_rows = list(cases) if cases is not None else [_case(index) for index in indices]
    return {
        "schema": AGGREGATOR.BATCH_SCHEMA,
        "mode": "systematic_historical_candidate_pool_replay",
        "development_not_a_result": True,
        "sample_size_requested": sample_size,
        "sample_size_processed": len(case_rows),
        "sample_size_completed": len(case_rows),
        "sample_size_failed": 0,
        "sample_size_historical_pool_unavailable": sum(
            case["status"] == "REPLAYED_POOL_UNAVAILABLE" for case in case_rows
        ),
        "shard": shard,
        "shards": 2,
        "population_readings": sample_size,
        "source_revision": source_revision,
        "record_sha256": "a" * 64,
        "cases": case_rows,
    }


def test_aggregate_candidate_pool_reports_reconciles_every_population_reading():
    result = AGGREGATOR.aggregate_batch_reports([
        _report(0, cases=[_case(0), _case(2, pool_status="MISSING")]),
        _report(1, cases=[_case(1), _case(3, pool_status="RECORDED_EMPTY")]),
    ], expected_sample_size=4, expected_shards=2)

    assert result["status"] == "PASS"
    assert result["sample_size_processed"] == 4
    assert result["sample_size_completed"] == 4
    assert result["sample_size_failed"] == 0
    assert result["coverage"] == {
        "unique_population_indices": 4,
        "duplicate_population_indices": 0,
        "missing_population_indices": 0,
        "unexpected_population_indices": 0,
    }
    assert result["summary"]["valid_complete_traces"] == 4
    assert result["summary"]["historical_pool_available_cases"] == 3
    assert result["summary"]["historical_pool_unavailable_cases"] == 1
    assert result["summary"]["readings_with_historical_true_candidate"] == 3
    assert result["summary"]["historical_candidate_pool_recall_rate"] == 1.0
    assert result["summary"]["current_accurate_but_not_law_reports"] == 4


def test_aggregate_rejects_missing_duplicate_and_incomplete_readings():
    result = AGGREGATOR.aggregate_batch_reports([
        _report(0, cases=[_case(0), _case(0)]),
        _report(1, cases=[_case(1), _case(3, trace_status="VALID_INCOMPLETE")]),
    ], expected_sample_size=4, expected_shards=2)

    assert result["status"] == "FAIL"
    assert result["coverage"]["duplicate_population_indices"] == 1
    assert result["coverage"]["missing_population_indices"] == 1
    assert result["summary"]["valid_complete_traces"] == 3
    assert any("duplicate population indices" in failure for failure in result["failures"])
    assert any("missing 1 population indices" in failure for failure in result["failures"])


def test_aggregate_rejects_different_source_revisions_or_source_records():
    first = _report(0)
    second = _report(1, source_revision="c" * 40)
    second["record_sha256"] = "d" * 64
    result = AGGREGATOR.aggregate_batch_reports(
        [first, second], expected_sample_size=4, expected_shards=2
    )
    assert result["status"] == "FAIL"
    assert any("different source revision" in failure for failure in result["failures"])
    assert any("different historical source record" in failure for failure in result["failures"])


def test_aggregate_rejects_missing_shard_reports_and_wrong_population_size():
    result = AGGREGATOR.aggregate_batch_reports(
        [_report(0)], expected_sample_size=4, expected_shards=2
    )
    assert result["status"] == "FAIL"
    assert result["missing_shards"] == [1]
    assert any("expected 2 shard reports" in failure for failure in result["failures"])
