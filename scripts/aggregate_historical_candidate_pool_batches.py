#!/usr/bin/env python3
"""Aggregate and fail-closed validate sharded historical candidate-pool replays.

This is a downstream candidate-pool autopsy, not a reproduction of historical
search generation and not a blind or independent benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from apedp_dyn.discovery_l2.search_trace import audit_search_trace

BATCH_SCHEMA = "apedp.mosaicx.historical-candidate-pool-autopsy/v1"
AGGREGATE_SCHEMA = "apedp.mosaicx.historical-candidate-pool-autopsy-aggregate/v1"
LIMITATION = (
    "This aggregate combines current-route replays of saved development candidate pools. "
    "It does not reproduce historical candidate generation, original runtime conditions, "
    "equal search budgets, or constitute blind, sealed, or independent validation."
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def aggregate_batch_reports(
    reports: Sequence[dict[str, Any]],
    *,
    expected_sample_size: int = 600,
    expected_shards: int = 10,
    record_path: Path | None = None,
    trace_directory: Path | None = None,
) -> dict[str, Any]:
    """Validate all expected shards and return one evidence-preserving aggregate."""
    failures: list[str] = []
    if not _is_int(expected_sample_size) or expected_sample_size < 0:
        raise ValueError("expected_sample_size must be a non-negative integer")
    if not _is_int(expected_shards) or expected_shards < 1:
        raise ValueError("expected_shards must be a positive integer")
    if len(reports) != expected_shards:
        failures.append(
            f"expected {expected_shards} shard reports, received {len(reports)}"
        )

    by_shard: dict[int, dict[str, Any]] = {}
    expected_source_revision: str | None = None
    expected_record_sha256: str | None = None
    expected_population: int | None = None
    expected_record_cases: dict[int, tuple[int, str, int]] = {}
    if record_path is not None:
        try:
            record_bytes = record_path.read_bytes()
            historical_record = json.loads(record_bytes)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            failures.append(f"historical source record cannot be read: {type(exc).__name__}: {exc}")
        else:
            if (
                not isinstance(historical_record, dict)
                or historical_record.get("set") != "drawn2"
                or historical_record.get("development_not_a_result") is not True
            ):
                failures.append("historical source record is not the development-only drawn2 dataset")
            else:
                expected_record_sha256 = hashlib.sha256(record_bytes).hexdigest()
                historical_rows = historical_record.get("rows")
                if not isinstance(historical_rows, list):
                    failures.append("historical source record has no rows array")
                    historical_rows = []
                population_index = 0
                for row_index, row in enumerate(historical_rows):
                    if not isinstance(row, dict):
                        failures.append(f"historical source row {row_index} is not an object")
                        continue
                    problem_key = row.get("problem_key")
                    row_readings = row.get("readings")
                    if not isinstance(problem_key, str) or not problem_key.strip():
                        failures.append(f"historical source row {row_index} has no problem key")
                    if not isinstance(row_readings, list):
                        failures.append(f"historical source row {row_index} has no readings array")
                        continue
                    for reading_index, _reading in enumerate(row_readings):
                        if isinstance(problem_key, str) and problem_key.strip():
                            expected_record_cases[population_index] = (
                                row_index, problem_key, reading_index
                            )
                        population_index += 1
                expected_population = population_index
                if expected_population != expected_sample_size:
                    failures.append(
                        f"historical source record contains {expected_population} readings, "
                        f"expected {expected_sample_size}"
                    )
    all_cases: list[dict[str, Any]] = []
    shard_metadata: list[dict[str, Any]] = []
    trace_file_checks = {
        "trace_files_checked": 0,
        "trace_files_missing": 0,
        "trace_file_hash_mismatches": 0,
        "trace_file_audit_mismatches": 0,
    }
    if trace_directory is None:
        failures.append("trace_directory is required to verify persisted per-case trace evidence")

    for report_index, report in enumerate(reports):
        if not isinstance(report, dict):
            failures.append(f"report {report_index} is not a JSON object")
            continue
        shard = report.get("shard")
        if not _is_int(shard) or not 0 <= shard < expected_shards:
            failures.append(f"report {report_index} has an invalid shard index")
            continue
        if shard in by_shard:
            failures.append(f"duplicate report for shard {shard}")
            continue
        by_shard[shard] = report

        if report.get("schema") != BATCH_SCHEMA:
            failures.append(f"shard {shard} has an unknown batch schema")
        if report.get("mode") != "systematic_historical_candidate_pool_replay":
            failures.append(f"shard {shard} has an unexpected replay mode")
        if report.get("development_not_a_result") is not True:
            failures.append(f"shard {shard} is not marked development-only")
        if report.get("sample_size_requested") != expected_sample_size:
            failures.append(f"shard {shard} requested a different sample size")
        if report.get("shards") != expected_shards:
            failures.append(f"shard {shard} declares a different shard count")

        source_revision = report.get("source_revision")
        if (
            not isinstance(source_revision, str)
            or len(source_revision) not in (40, 64)
            or any(char not in "0123456789abcdef" for char in source_revision)
        ):
            failures.append(f"shard {shard} has an invalid source revision")
        elif expected_source_revision is None:
            expected_source_revision = source_revision
        elif source_revision != expected_source_revision:
            failures.append(f"shard {shard} was generated from a different source revision")

        record_sha = report.get("record_sha256")
        if (
            not isinstance(record_sha, str)
            or len(record_sha) != 64
            or any(char not in "0123456789abcdef" for char in record_sha)
        ):
            failures.append(f"shard {shard} has an invalid source-record digest")
        elif expected_record_sha256 is None:
            expected_record_sha256 = record_sha
        elif record_sha != expected_record_sha256:
            failures.append(f"shard {shard} used a different historical source record")

        population = report.get("population_readings")
        if not _is_int(population) or population < expected_sample_size:
            failures.append(f"shard {shard} has an invalid historical population size")
        elif expected_population is None:
            expected_population = population
        elif population != expected_population:
            failures.append(f"shard {shard} declares a different population size")

        cases = report.get("cases")
        if not isinstance(cases, list):
            failures.append(f"shard {shard} has no cases array")
            cases = []
        processed = report.get("sample_size_processed")
        completed = report.get("sample_size_completed")
        failed = report.get("sample_size_failed")
        if not _is_int(processed) or processed != len(cases):
            failures.append(f"shard {shard} processed count does not match its cases")
        if not _is_int(completed) or not _is_int(failed):
            failures.append(f"shard {shard} has invalid completed/failed counts")
        elif completed + failed != len(cases):
            failures.append(f"shard {shard} completed and failed counts do not reconcile")

        case_ids: list[int] = []
        completed_cases = 0
        failed_cases = 0
        unavailable_pools = 0
        for case_index, case in enumerate(cases):
            if not isinstance(case, dict):
                failures.append(f"shard {shard} case {case_index} is not an object")
                continue
            population_index = case.get("population_index")
            if not _is_int(population_index) or not 0 <= population_index < expected_sample_size:
                failures.append(f"shard {shard} case {case_index} has an invalid population index")
            else:
                case_ids.append(population_index)

            if case.get("status") not in {"REPLAYED", "REPLAYED_POOL_UNAVAILABLE"}:
                failures.append(f"shard {shard} case {case_index} did not replay successfully")
                failed_cases += 1
            else:
                completed_cases += 1
            if case.get("historical_candidate_pool_status") not in {"RECORDED", "RECORDED_EMPTY"}:
                unavailable_pools += 1
            if case.get("trace_status") != "VALID_COMPLETE" or case.get("trace_valid") is not True or case.get("trace_complete") is not True:
                failures.append(f"shard {shard} case {case_index} lacks a VALID_COMPLETE trace")

            is_replayed_case = case.get("status") in {"REPLAYED", "REPLAYED_POOL_UNAVAILABLE"}
            if is_replayed_case:
                receipt = case.get("trace_file_receipt")
                reading_index = case.get("reading_index")
                expected_trace_name = (
                    f"case-{population_index:04d}-reading-{reading_index}.jsonl"
                    if _is_int(population_index) and _is_int(reading_index) and reading_index >= 0
                    else None
                )
                if not isinstance(receipt, dict):
                    failures.append(f"shard {shard} case {case_index} has no persisted trace-file receipt")
                else:
                    trace_name = receipt.get("name")
                    trace_digest = receipt.get("sha256")
                    trace_bytes = receipt.get("bytes")
                    recorded_audit = receipt.get("audit")
                    if (
                        not isinstance(trace_name, str)
                        or Path(trace_name).name != trace_name
                        or trace_name != expected_trace_name
                    ):
                        failures.append(f"shard {shard} case {case_index} has an unsafe or mismatched trace filename")
                    if (
                        not isinstance(trace_digest, str)
                        or len(trace_digest) != 64
                        or any(char not in "0123456789abcdef" for char in trace_digest)
                    ):
                        failures.append(f"shard {shard} case {case_index} has an invalid trace-file SHA-256")
                    if not _is_int(trace_bytes) or trace_bytes <= 0:
                        failures.append(f"shard {shard} case {case_index} has an invalid trace-file byte count")
                    required_audit_fields = ("status", "valid", "complete", "event_count", "errors", "warnings")
                    if (
                        not isinstance(recorded_audit, dict)
                        or any(field not in recorded_audit for field in required_audit_fields)
                        or recorded_audit.get("status") != "VALID_COMPLETE"
                        or recorded_audit.get("valid") is not True
                        or recorded_audit.get("complete") is not True
                        or recorded_audit.get("status") != case.get("trace_status")
                        or recorded_audit.get("valid") is not case.get("trace_valid")
                        or recorded_audit.get("complete") is not case.get("trace_complete")
                    ):
                        failures.append(f"shard {shard} case {case_index} trace-file audit receipt is incomplete or inconsistent")

                    if trace_directory is not None and isinstance(trace_name, str) and Path(trace_name).name == trace_name:
                        trace_path = trace_directory / trace_name
                        if not trace_path.is_file():
                            trace_file_checks["trace_files_missing"] += 1
                            failures.append(f"shard {shard} case {case_index} persisted trace file is missing")
                        else:
                            trace_file_checks["trace_files_checked"] += 1
                            try:
                                payload = trace_path.read_bytes()
                                if (
                                    not _is_int(trace_bytes)
                                    or len(payload) != trace_bytes
                                    or not isinstance(trace_digest, str)
                                    or hashlib.sha256(payload).hexdigest() != trace_digest
                                ):
                                    trace_file_checks["trace_file_hash_mismatches"] += 1
                                    failures.append(f"shard {shard} case {case_index} persisted trace bytes do not match the receipt")
                                else:
                                    persisted_events: list[dict[str, Any]] = []
                                    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
                                        if not line.strip():
                                            continue
                                        event = json.loads(line)
                                        if not isinstance(event, dict):
                                            raise ValueError(f"trace line {line_number} is not an object")
                                        persisted_events.append(event)
                                    persisted_audit = audit_search_trace(persisted_events)
                                    if (
                                        not isinstance(recorded_audit, dict)
                                        or any(persisted_audit.get(field) != recorded_audit.get(field) for field in required_audit_fields)
                                        or persisted_audit.get("status") != "VALID_COMPLETE"
                                        or persisted_audit.get("valid") is not True
                                        or persisted_audit.get("complete") is not True
                                        or persisted_audit.get("source_revision") != expected_source_revision
                                    ):
                                        trace_file_checks["trace_file_audit_mismatches"] += 1
                                        failures.append(f"shard {shard} case {case_index} persisted trace audit differs from its receipt or shard source revision")
                            except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
                                trace_file_checks["trace_file_audit_mismatches"] += 1
                                failures.append(f"shard {shard} case {case_index} persisted trace cannot be independently audited")

            pool_status = case.get("historical_candidate_pool_status")
            candidate_count = case.get("historical_candidate_count")
            candidate_labels = case.get("historical_candidate_labels")
            if (
                not _is_int(candidate_count) or candidate_count < 0
                or not isinstance(candidate_labels, dict)
                or any(not _is_int(count) or count < 0 for count in candidate_labels.values())
                or sum(candidate_labels.values()) != candidate_count
            ):
                failures.append(
                    f"shard {shard} case {case_index} candidate-label totals do not reconcile"
                )
            if pool_status not in {
                "RECORDED", "RECORDED_EMPTY", "MISSING", "NULL",
                "INVALID_TYPE", "INVALID_ITEMS",
            }:
                failures.append(f"shard {shard} case {case_index} has an unknown historical pool status")
            if record_path is not None and _is_int(population_index):
                expected_identity = expected_record_cases.get(population_index)
                actual_identity = (
                    case.get("row_index"), case.get("problem_key"), case.get("reading_index")
                )
                if expected_identity != actual_identity:
                    failures.append(
                        f"shard {shard} population index {population_index} does not match "
                        "its historical source row/problem/reading identity"
                    )
            expected_case_status = (
                "REPLAYED" if pool_status in {"RECORDED", "RECORDED_EMPTY"}
                else "REPLAYED_POOL_UNAVAILABLE"
            )
            if case.get("status") != expected_case_status:
                failures.append(f"shard {shard} case {case_index} misstates historical pool availability")
        if len(case_ids) != len(set(case_ids)):
            failures.append(f"shard {shard} contains duplicate population indices")
        if _is_int(completed) and completed != completed_cases:
            failures.append(f"shard {shard} completed count disagrees with case statuses")
        if _is_int(failed) and failed != failed_cases:
            failures.append(f"shard {shard} failed count disagrees with case statuses")
        reported_unavailable = report.get("sample_size_historical_pool_unavailable")
        if not _is_int(reported_unavailable) or reported_unavailable != unavailable_pools:
            failures.append(f"shard {shard} historical unavailable-pool count disagrees with cases")
        summary = report.get("summary")
        if not isinstance(summary, dict):
            failures.append(f"shard {shard} has no summary object")
        else:
            expected_case_statuses = dict(sorted(Counter(
                str(case.get("status", "MISSING")) for case in cases if isinstance(case, dict)
            ).items()))
            expected_trace_statuses = dict(sorted(Counter(
                str(case.get("trace_status", "MISSING")) for case in cases if isinstance(case, dict)
            ).items()))
            expected_attributions = dict(sorted(Counter(
                str(case.get("attribution_category", "MISSING"))
                for case in cases if isinstance(case, dict)
            ).items()))
            if summary.get("case_statuses") != expected_case_statuses:
                failures.append(f"shard {shard} case-status summary disagrees with its cases")
            if summary.get("trace_statuses") != expected_trace_statuses:
                failures.append(f"shard {shard} trace-status summary disagrees with its cases")
            if summary.get("attribution_categories") != expected_attributions:
                failures.append(f"shard {shard} attribution summary disagrees with its cases")
            expected_candidate_labels: Counter[str] = Counter()
            expected_route_labels = Counter(
                str(case.get("historical_route_label") or "NONE")
                for case in cases if isinstance(case, dict)
            )
            expected_current_actions = Counter(
                str(case.get("current_replay_action") or "NONE")
                for case in cases
                if isinstance(case, dict)
                and case.get("status") in {"REPLAYED", "REPLAYED_POOL_UNAVAILABLE"}
            )
            expected_current_law_labels = Counter(
                str(case.get("current_replay_law_label") or "UNSCORED")
                for case in cases
                if isinstance(case, dict)
                and case.get("status") in {"REPLAYED", "REPLAYED_POOL_UNAVAILABLE"}
            )
            for case in cases:
                if isinstance(case, dict) and isinstance(case.get("historical_candidate_labels"), dict):
                    expected_candidate_labels.update({
                        str(label): int(count)
                        for label, count in case["historical_candidate_labels"].items()
                        if _is_int(count) and count >= 0
                    })
            for field, expected_counts in (
                ("historical_candidate_labels", dict(sorted(expected_candidate_labels.items()))),
                ("historical_route_labels", dict(sorted(expected_route_labels.items()))),
                ("current_replay_actions", dict(sorted(expected_current_actions.items()))),
                ("current_replay_law_labels", dict(sorted(expected_current_law_labels.items()))),
            ):
                if summary.get(field) != expected_counts:
                    failures.append(f"shard {shard} {field} summary disagrees with its cases")
            if summary.get("valid_complete_traces") != sum(
                case.get("trace_status") == "VALID_COMPLETE"
                for case in cases if isinstance(case, dict)
            ):
                failures.append(f"shard {shard} trace summary disagrees with its cases")

        expected_shard_indices = list(range(shard, expected_sample_size, expected_shards))
        if sorted(case_ids) != expected_shard_indices:
            failures.append(f"shard {shard} does not contain its exact non-overlapping population slice")
        all_cases.extend(case for case in cases if isinstance(case, dict))
        shard_metadata.append({
            "shard": shard,
            "processed": processed,
            "completed": completed,
            "failed": failed,
            "historical_pool_unavailable": report.get("sample_size_historical_pool_unavailable"),
        })

    if record_path is not None:
        shard_digests = {
            report.get("record_sha256")
            for report in by_shard.values()
            if isinstance(report.get("record_sha256"), str)
        }
        if shard_digests and shard_digests != {expected_record_sha256}:
            failures.append("shard source-record digests do not match the supplied historical record")

    missing_shards = sorted(set(range(expected_shards)) - set(by_shard))
    if missing_shards:
        failures.append(f"missing shard reports: {missing_shards}")

    population_indices = [
        case["population_index"]
        for case in all_cases
        if _is_int(case.get("population_index"))
    ]
    duplicate_indices = len(population_indices) - len(set(population_indices))
    missing_indices = sorted(set(range(expected_sample_size)) - set(population_indices))
    unexpected_indices = sorted(set(population_indices) - set(range(expected_sample_size)))
    if duplicate_indices:
        failures.append(f"aggregate has {duplicate_indices} duplicate population indices")
    if missing_indices:
        failures.append(f"aggregate is missing {len(missing_indices)} population indices")
    if unexpected_indices:
        failures.append(f"aggregate has {len(unexpected_indices)} unexpected population indices")

    case_statuses = Counter(str(case.get("status", "MISSING")) for case in all_cases)
    trace_statuses = Counter(str(case.get("trace_status", "MISSING")) for case in all_cases)
    attribution_categories = Counter(
        str(case.get("attribution_category", "MISSING")) for case in all_cases
    )
    route_labels = Counter(str(case.get("historical_route_label") or "NONE") for case in all_cases)
    current_actions = Counter(str(case.get("current_replay_action") or "NONE") for case in all_cases)
    current_law_labels = Counter(str(case.get("current_replay_law_label") or "UNSCORED") for case in all_cases)
    candidate_labels: Counter[str] = Counter()
    for case in all_cases:
        labels = case.get("historical_candidate_labels", {})
        if isinstance(labels, dict):
            for label, count in labels.items():
                if _is_int(count) and count >= 0:
                    candidate_labels[str(label)] += count
                else:
                    failures.append(f"case {case.get('population_index')} has an invalid candidate-label count")

    pool_available = [
        case for case in all_cases
        if case.get("historical_candidate_pool_status") in {"RECORDED", "RECORDED_EMPTY"}
    ]
    true_candidate_readings = sum(
        case.get("historical_candidate_labels", {}).get("the law", 0) > 0
        for case in pool_available
        if isinstance(case.get("historical_candidate_labels"), dict)
    )
    current_refusals = sum(case.get("current_replay_reported") is False for case in all_cases)
    valid_complete_traces = sum(case.get("trace_status") == "VALID_COMPLETE" for case in all_cases)
    completed_total = sum(
        report.get("sample_size_completed", 0)
        for report in by_shard.values()
        if _is_int(report.get("sample_size_completed"))
    )
    failed_total = sum(
        report.get("sample_size_failed", 0)
        for report in by_shard.values()
        if _is_int(report.get("sample_size_failed"))
    )
    processed_total = sum(
        report.get("sample_size_processed", 0)
        for report in by_shard.values()
        if _is_int(report.get("sample_size_processed"))
    )
    status = "PASS" if (
        not failures
        and processed_total == expected_sample_size
        and completed_total == expected_sample_size
        and valid_complete_traces == expected_sample_size
        and trace_directory is not None
        and trace_file_checks["trace_files_checked"] == expected_sample_size
        and trace_file_checks["trace_files_missing"] == 0
        and trace_file_checks["trace_file_hash_mismatches"] == 0
        and trace_file_checks["trace_file_audit_mismatches"] == 0
    ) else "FAIL"

    return {
        "schema": AGGREGATE_SCHEMA,
        "mode": "aggregated_systematic_historical_candidate_pool_autopsy",
        "status": status,
        "development_not_a_result": True,
        "limitation": LIMITATION,
        "sample_size_requested": expected_sample_size,
        "sample_size_processed": processed_total,
        "sample_size_completed": completed_total,
        "sample_size_failed": failed_total,
        "shards_expected": expected_shards,
        "shards_received": len(by_shard),
        "missing_shards": missing_shards,
        "population_readings": expected_population,
        "source_revision": expected_source_revision,
        "record_sha256": expected_record_sha256,
        "coverage": {
            "unique_population_indices": len(set(population_indices)),
            "duplicate_population_indices": duplicate_indices,
            "missing_population_indices": len(missing_indices),
            "unexpected_population_indices": len(unexpected_indices),
        },
        "summary": {
            "case_statuses": dict(sorted(case_statuses.items())),
            "trace_statuses": dict(sorted(trace_statuses.items())),
            "valid_complete_traces": valid_complete_traces,
            "attribution_categories": dict(sorted(attribution_categories.items())),
            "historical_route_labels": dict(sorted(route_labels.items())),
            "historical_candidate_labels": dict(sorted(candidate_labels.items())),
            "historical_pool_available_cases": len(pool_available),
            "historical_pool_unavailable_cases": sum(
                case.get("historical_candidate_pool_status") not in {"RECORDED", "RECORDED_EMPTY"}
                for case in all_cases
            ),
            "readings_with_historical_true_candidate": true_candidate_readings,
            "historical_candidate_pool_recall_rate": (
                round(true_candidate_readings / len(pool_available), 4) if pool_available else None
            ),
            "current_replay_actions": dict(sorted(current_actions.items())),
            "current_replay_law_labels": dict(sorted(current_law_labels.items())),
            "current_true_law_reports": current_law_labels.get("the law", 0),
            "current_accurate_but_not_law_reports": current_law_labels.get("accurate beyond its table", 0),
            "current_wrong_reports": current_law_labels.get("wrong", 0),
            "current_refusals": current_refusals,
        },
        "shards": sorted(shard_metadata, key=lambda item: item["shard"]),
        "failures": failures,
        "trace_file_checks": trace_file_checks,
        "cases": sorted(
            all_cases,
            key=lambda case: case.get("population_index", -1)
            if _is_int(case.get("population_index")) else -1,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=600)
    parser.add_argument("--shards", type=int, default=10)
    parser.add_argument("--record", type=Path, required=True, help="frozen historical development source record")
    parser.add_argument(
        "--trace-dir", type=Path, required=True,
        help="directory containing the persisted per-case JSONL traces from all downloaded shards",
    )
    args = parser.parse_args(argv)
    reports: list[dict[str, Any]] = []
    load_failures: list[str] = []
    paths = sorted(args.input_dir.glob("batch-*-of-*.json"))
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            load_failures.append(f"{path.name}: {type(exc).__name__}: {exc}")
            continue
        if not isinstance(payload, dict):
            load_failures.append(f"{path.name}: report is not a JSON object")
            continue
        reports.append(payload)
    try:
        result = aggregate_batch_reports(
            reports, expected_sample_size=args.sample_size, expected_shards=args.shards,
            record_path=args.record,
            trace_directory=args.trace_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if load_failures:
        result["status"] = "FAIL"
        result["failures"].extend(load_failures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=2))
    return 0 if result["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
