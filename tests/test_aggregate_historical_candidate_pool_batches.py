from __future__ import annotations

import hashlib
import importlib.util
from collections import Counter
from pathlib import Path

from apedp_dyn.discovery_l2.search_trace import SearchTrace, audit_search_trace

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
        "trace_file_receipt": {
            "name": f"case-{index:04d}-reading-{index % 2}.jsonl",
            "sha256": "a" * 64,
            "bytes": 1,
            "audit": {
                "status": trace_status,
                "valid": True,
                "complete": trace_status == "VALID_COMPLETE",
                "event_count": 4,
                "errors": [],
                "warnings": [],
            },
        },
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


def _write_complete_trace(trace_directory: Path, filename: str, source_revision: str) -> dict:
    trace_path = trace_directory / filename
    trace = SearchTrace(trace_path, run_id=f"persisted-{filename}")
    trace.emit(
        "run_started",
        row_count=100,
        input_names=["a", "b"],
        input_count=2,
        noise_model="relative",
        seed=0,
        confirmation_budget_rows=30,
        candidate_limit=12,
        run_budget_policy="caller_unspecified",
        run_budget_cpu_seconds=None,
        run_budget_wall_seconds=None,
        development_data_sha256="1" * 64,
        first_pass_grammar_sha256="2" * 64,
        first_pass_grammar={
            "binary_operators": ["*", "+", "-", "/"],
            "unary_operators": ["cos", "exp", "inv", "log", "sin", "sq", "sqrt"],
            "max_complexity": 6,
            "implementation_sha256": "2" * 64,
        },
        search_implementation_sha256="3" * 64,
        trace_implementation_sha256="4" * 64,
        confirmation_pool_sha256="5" * 64,
        confirmation_pool_row_count=100,
        confirmation_pool_column_count=2,
        dataset_id="persisted-autopsy-test",
        split_id="dev-pool-v1",
        dataset_version="fixture-v1",
        source_revision=source_revision,
        runtime_python="3.12.0",
        runtime_platform="linux-test",
        runtime_numpy="2.0.0",
        runtime_pandas="2.2.0",
        runtime_scipy="1.14.0",
        runtime_sympy="1.13.0",
    )
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search", rows_read=0)
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    payload = trace_path.read_bytes()
    fields = ("status", "valid", "complete", "event_count", "errors", "warnings")
    return {
        "name": filename,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "audit": {field: audit.get(field) for field in fields},
    }


def _attach_persisted_trace_files(reports, trace_directory: Path) -> None:
    for report in reports:
        for case in report["cases"]:
            filename = f"case-{case['population_index']:04d}-reading-{case['reading_index']}.jsonl"
            case["trace_file_receipt"] = _write_complete_trace(
                trace_directory, filename, report["source_revision"]
            )


def test_aggregate_candidate_pool_reports_reconciles_every_population_reading(tmp_path):
    reports = [
        _report(0, cases=[_case(0), _case(2, pool_status="MISSING")]),
        _report(1, cases=[_case(1), _case(3, pool_status="RECORDED_EMPTY")]),
    ]
    _attach_persisted_trace_files(reports, tmp_path)
    result = AGGREGATOR.aggregate_batch_reports(
        reports,
        expected_sample_size=4,
        expected_shards=2,
        trace_directory=tmp_path,
    )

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
    reports = [first, second]
    _attach_persisted_trace_files(reports, tmp_path)
    first["record_sha256"] = second["record_sha256"] = record_digest
    result = AGGREGATOR.aggregate_batch_reports(
        reports,
        expected_sample_size=4,
        expected_shards=2,
        record_path=record_path,
        trace_directory=tmp_path,
    )
    assert result["status"] == "PASS"
    assert result["record_sha256"] == record_digest
    assert result["population_readings"] == 4

    second["record_sha256"] = "f" * 64
    bad = AGGREGATOR.aggregate_batch_reports(
        reports,
        expected_sample_size=4,
        expected_shards=2,
        record_path=record_path,
        trace_directory=tmp_path,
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


def test_aggregate_reopens_and_reaudits_persisted_trace_files(tmp_path):
    reports = [_report(0), _report(1)]
    _attach_persisted_trace_files(reports, tmp_path)

    valid = AGGREGATOR.aggregate_batch_reports(
        reports,
        expected_sample_size=4,
        expected_shards=2,
        trace_directory=tmp_path,
    )
    assert valid["status"] == "PASS"
    assert valid["trace_file_checks"] == {
        "trace_files_checked": 4,
        "trace_files_missing": 0,
        "trace_file_hash_mismatches": 0,
        "trace_file_audit_mismatches": 0,
    }

    first_name = reports[0]["cases"][0]["trace_file_receipt"]["name"]
    second_name = reports[1]["cases"][0]["trace_file_receipt"]["name"]
    (tmp_path / first_name).write_text("tampered after shard completion\n", encoding="utf-8")
    (tmp_path / second_name).unlink()

    invalid = AGGREGATOR.aggregate_batch_reports(
        reports,
        expected_sample_size=4,
        expected_shards=2,
        trace_directory=tmp_path,
    )
    assert invalid["status"] == "FAIL"
    assert invalid["trace_file_checks"]["trace_file_hash_mismatches"] == 1
    assert invalid["trace_file_checks"]["trace_files_missing"] == 1
    assert any("persisted trace file is missing" in failure for failure in invalid["failures"])
    assert any("persisted trace bytes do not match" in failure for failure in invalid["failures"])


def test_aggregate_cannot_pass_without_a_persisted_trace_directory():
    result = AGGREGATOR.aggregate_batch_reports(
        [_report(0), _report(1)],
        expected_sample_size=4,
        expected_shards=2,
    )
    assert result["status"] == "FAIL"
    assert any("trace_directory is required" in failure for failure in result["failures"])

