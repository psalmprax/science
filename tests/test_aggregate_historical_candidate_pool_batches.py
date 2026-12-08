from __future__ import annotations

import importlib.util
from collections import Counter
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
        "row_index": index // 2,
        "problem_key": f"problem-{index // 2}",
        "reading_index": index % 2,
        "status": "REPLAYED_POOL_UNAVAILABLE" if unavailable else "REPLAYED",
        "historical_candidate_pool_status": pool_status,
        "historical_candidate_count": 3 if pool_status == "RECORDED" else 0,
        "trace_status": trace_status,
        "trace_valid": True,
        "trace_complete": trace_status == "VALID_COMPLETE",
        "attribution_category": "UNKNOWN",
        "historical_route_label": "wrong",
        "historical_candidate_labels": (
            {"the law": 1, "wrong": 2} if pool_status == "RECORDED" else {}
        ),
        "current_replay_action": "equivalent_class",
        "current_replay_law_label": "accurate beyond its table",
        "current_replay_reported": True,
    }


def _report(shard: int, *, sample_size: int = 4, cases=None, source_revision: str = "b" * 40):
    indices = list(range(shard, sample_size, 2))
    case_rows = list(cases) if cases is not None else [_case(index) for index in indices]
    candidate_labels = Counter()
    for case in case_rows:
        candidate_labels.update(case["historical_candidate_labels"])
    successful = [
        case for case in case_rows
        if case["status"] in {"REPLAYED", "REPLAYED_POOL_UNAVAILABLE"}
    ]
    summary = {
        "case_statuses": dict(sorted(Counter(case["status"] for case in case_rows).items())),
        "trace_statuses": dict(sorted(Counter(case["trace_status"] for case in case_rows).items())),
        "attribution_categories": dict(sorted(Counter(case["attribution_category"] for case in successful).items())),
        "historical_candidate_labels": dict(sorted(candidate_labels.items())),
        "historical_route_labels": dict(sorted(Counter(
            str(case["historical_route_label"] or "NONE") for case in case_rows
        ).items())),
        "current_replay_actions": dict(sorted(Counter(
            str(case["current_replay_action"] or "NONE") for case in successful
        ).items())),
        "current_replay_law_labels": dict(sorted(Counter(
            str(case["current_replay_law_label"] or "UNSCORED") for case in successful
        ).items())),
        "valid_complete_traces": sum(case["trace_status"] == "VALID_COMPLETE" for case in case_rows),
    }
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
        "summary": summary,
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
    assert result["summary"]["readings_with_historical_true_candidate"] == 2
    assert result["summary"]["historical_candidate_pool_recall_rate"] == 0.6667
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



def test_aggregate_binds_shard_reports_to_exact_historical_source_record(tmp_path):
    import hashlib
    import json

    record = {
        "set": "drawn2",
        "development_not_a_result": True,
        "rows": [
            {"problem_key": f"problem-{index}", "readings": [{"seed": 0}, {"seed": 1}]}
            for index in range(2)
        ],
    }
    record_path = tmp_path / "round2.json"
    payload = json.dumps(record, sort_keys=True).encode("utf-8")
    record_path.write_bytes(payload)
    record_digest = hashlib.sha256(payload).hexdigest()

    first = _report(0)
    second = _report(1)
    first["record_sha256"] = second["record_sha256"] = record_digest
    result = AGGREGATOR.aggregate_batch_reports(
        [first, second],
        expected_sample_size=4,
        expected_shards=2,
        record_path=record_path,
    )
    assert result["status"] == "PASS"
    assert result["record_sha256"] == record_digest
    assert result["population_readings"] == 4

    second["record_sha256"] = "f" * 64
    bad = AGGREGATOR.aggregate_batch_reports(
        [first, second],
        expected_sample_size=4,
        expected_shards=2,
        record_path=record_path,
    )
    assert bad["status"] == "FAIL"
    assert any("different historical source record" in item for item in bad["failures"])



def test_aggregate_rejects_shard_summary_that_disagrees_with_case_level_labels():
    first = _report(0)
    second = _report(1)
    first["summary"]["historical_candidate_labels"]["the law"] = 999

    result = AGGREGATOR.aggregate_batch_reports(
        [first, second], expected_sample_size=4, expected_shards=2
    )

    assert result["status"] == "FAIL"
    assert any("historical_candidate_labels summary disagrees" in item for item in result["failures"])
