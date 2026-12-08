#!/usr/bin/env python3
"""Systematic batch replay of recorded round-2 candidate pools.

This is a downstream candidate-pool autopsy. It does not reproduce the original
candidate-generation process, does not create a blind benchmark, and does not
turn historical evaluator labels into proposer inputs. Labels are consumed only
after each replay returns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from apedp_dyn.discovery_l2.search_trace import audit_search_trace  # noqa: E402
from replay_historical_candidate_pool import (  # noqa: E402
    historical_candidates_from_reading,
    run_replay,
)


SCHEMA = "apedp.mosaicx.historical-candidate-pool-autopsy/v1"
LIMITATION = (
    "Historical candidate-pool replay only: proposals are read from the recorded "
    "development record and passed through today's refined route. This does not "
    "reproduce historical search generation, compare equal search budgets, or "
    "constitute blind, sealed, or independent validation."
)


def systematic_sample_indices(population_size: int, sample_size: int) -> list[int]:
    """Return deterministic midpoint-spaced indices over a flattened population."""
    if population_size < 0:
        raise ValueError("population_size must be non-negative")
    if sample_size < 0:
        raise ValueError("sample_size must be non-negative")
    if sample_size > population_size:
        raise ValueError("sample_size cannot exceed population_size")
    if sample_size == 0:
        return []
    if sample_size == population_size:
        return list(range(population_size))
    return [
        ((2 * index + 1) * population_size) // (2 * sample_size)
        for index in range(sample_size)
    ]


def select_batch_cases(
    record: dict[str, Any],
    *,
    sample_size: int,
    shard: int = 0,
    shards: int = 1,
) -> list[dict[str, Any]]:
    """Select a deterministic, evenly spaced sample of row/readings.

    Sampling is over the record's row order and each row's reading order. Shards
    partition the already selected sample without overlap.
    """
    if shards < 1:
        raise ValueError("shards must be at least one")
    if shard < 0 or shard >= shards:
        raise ValueError("shard must be in [0, shards)")
    rows = record.get("rows")
    if not isinstance(rows, list):
        raise ValueError("record must contain a rows array")
    population: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"record row {row_index} must be an object")
        problem_key = row.get("problem_key")
        if not isinstance(problem_key, str) or not problem_key.strip():
            raise ValueError(f"record row {row_index} must contain a non-empty problem_key")
        readings = row.get("readings")
        if not isinstance(readings, list):
            raise ValueError(f"record row {row_index} must contain a readings array")
        for reading_index, reading in enumerate(readings):
            if not isinstance(reading, dict):
                raise ValueError(
                    f"record row {row_index} reading {reading_index} must be an object"
                )
            population.append({
                "population_index": len(population),
                "row_index": row_index,
                "problem_key": problem_key,
                "reading_index": reading_index,
            })
    selected_indices = systematic_sample_indices(len(population), sample_size)
    selected = [population[index] for index in selected_indices]
    return selected[shard::shards]


def _audit_partial_trace(trace_path: Path) -> dict[str, Any] | None:
    if not trace_path.is_file():
        return None
    try:
        events = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError):
        return {"status": "UNREADABLE", "valid": False, "complete": False}
    audit = audit_search_trace(events)
    return {
        "status": audit["status"],
        "valid": audit["valid"],
        "complete": audit["complete"],
        "event_count": audit["event_count"],
        "errors": audit["errors"],
        "warnings": audit["warnings"],
    }


def _persisted_trace_receipt(
    trace_path: Path,
    trace_report: dict[str, Any],
) -> dict[str, Any]:
    """Record the exact persisted trace bytes and the audit result that produced them."""
    payload = trace_path.read_bytes()
    if not payload:
        raise ValueError("persisted search trace is empty")
    audit_fields = ("status", "valid", "complete", "event_count", "errors", "warnings")
    if any(field not in trace_report for field in audit_fields):
        raise ValueError("search trace report is missing audit receipt fields")
    return {
        "name": trace_path.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "audit": {field: trace_report.get(field) for field in audit_fields},
    }


def run_batch(
    record_path: Path,
    *,
    source_revision: str,
    output_dir: Path,
    sample_size: int,
    shard: int = 0,
    shards: int = 1,
) -> dict[str, Any]:
    if not record_path.is_file():
        raise ValueError(f"record does not exist: {record_path}")
    record_bytes = record_path.read_bytes()
    record = json.loads(record_bytes)
    if record.get("set") != "drawn2" or record.get("development_not_a_result") is not True:
        raise ValueError("batch replay requires the development-only round-2 drawn2 record")
    selected = select_batch_cases(
        record, sample_size=sample_size, shard=shard, shards=shards
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    source_digest = hashlib.sha256(record_bytes).hexdigest()
    results: list[dict[str, Any]] = []

    for case in selected:
        population_index = int(case["population_index"])
        problem_key = case.get("problem_key")
        reading_index = int(case["reading_index"])
        stem = f"case-{population_index:04d}-reading-{reading_index}"
        trace_path = output_dir / f"{stem}.jsonl"
        report_path = output_dir / f"{stem}.json"
        if trace_path.exists() or report_path.exists():
            raise FileExistsError(f"refusing to overwrite existing batch case {stem}")
        historical_row = record["rows"][int(case["row_index"])]
        historical_reading = historical_row["readings"][reading_index]
        historical_candidates, historical_pool_status = (
            historical_candidates_from_reading(historical_reading)
        )
        historical_route_law = historical_reading.get("route_law")
        if not isinstance(historical_route_law, dict):
            historical_route_law = {}
        historical_candidate_labels = Counter(
            str(candidate.get("counted") or "UNLABELLED")
            for candidate in historical_candidates
            if isinstance(candidate, dict)
        )
        historical_case_fields = {
            "historical_route_label": historical_route_law.get("counted"),
            "historical_candidate_labels": dict(
                sorted(historical_candidate_labels.items())
            ),
            "historical_candidate_count": len(historical_candidates),
            "historical_candidate_pool_status": historical_pool_status,
            "historical_reading_error": (
                str(historical_reading.get("error"))
                if historical_reading.get("error") is not None else None
            ),
        }
        try:
            report = run_replay(
                record_path,
                str(problem_key),
                reading_index,
                source_revision,
                trace_path,
                record_data=record,
            )
            report_path.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            trace_report = report.get("trace")
            if not isinstance(trace_report, dict):
                raise ValueError("historical replay report has no trace audit object")
            trace_file_receipt = _persisted_trace_receipt(trace_path, trace_report)
            attribution = report.get("evaluator_miss_attribution", {}).get("result", {})
            replay_pool_status = report.get("historical", {}).get(
                "candidate_pool_status", historical_pool_status
            )
            replay_case_status = (
                "REPLAYED"
                if replay_pool_status in {"RECORDED", "RECORDED_EMPTY"}
                else "REPLAYED_POOL_UNAVAILABLE"
            )
            results.append({
                **case,
                **historical_case_fields,
                "historical_candidate_pool_status": replay_pool_status,
                "status": replay_case_status,
                "report_path": str(report_path),
                "trace_path": str(trace_path),
                "trace_file_receipt": trace_file_receipt,
                "trace_status": report.get("trace", {}).get("status"),
                "trace_valid": report.get("trace", {}).get("valid"),
                "trace_complete": report.get("trace", {}).get("complete"),
                "attribution_category": attribution.get("category", "MISSING"),
                "current_replay_action": report.get("current_replay", {}).get("action"),
                "current_replay_reported": report.get("current_replay", {}).get("reported"),
                "current_replay_law_label": report.get("current_replay", {}).get("law_label"),
                "current_replay_law_counting_error": report.get("current_replay", {}).get(
                    "law_counting_error"
                ),
            })
        except Exception as exc:  # noqa: BLE001 - batch report preserves per-case failure
            partial_trace = _audit_partial_trace(trace_path)
            results.append({
                **case,
                **historical_case_fields,
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
                "trace_path": str(trace_path) if trace_path.exists() else None,
                "trace_status": (
                    partial_trace.get("status", "UNKNOWN")
                    if partial_trace is not None else "MISSING"
                ),
                "trace_valid": (
                    partial_trace.get("valid")
                    if partial_trace is not None else False
                ),
                "trace_complete": (
                    partial_trace.get("complete")
                    if partial_trace is not None else False
                ),
                "partial_trace_audit": partial_trace,
            })

    replayed_statuses = {"REPLAYED", "REPLAYED_POOL_UNAVAILABLE"}
    trace_statuses = Counter(str(item.get("trace_status") or "MISSING") for item in results)
    attribution_categories = Counter(
        str(item.get("attribution_category") or "MISSING")
        for item in results if item.get("status") in replayed_statuses
    )
    historical_route_labels = Counter(
        str(item.get("historical_route_label") or "NONE")
        for item in results
    )
    current_actions = Counter(
        str(item.get("current_replay_action") or "NONE")
        for item in results if item.get("status") in replayed_statuses
    )
    current_law_labels = Counter(
        str(item.get("current_replay_law_label") or "UNSCORED")
        for item in results if item.get("status") in replayed_statuses
    )
    candidate_labels: Counter[str] = Counter()
    for item in results:
        labels = item.get("historical_candidate_labels", {})
        if isinstance(labels, dict):
            candidate_labels.update({str(key): int(value) for key, value in labels.items()})

    processed_case_count = len(results)
    replayed_case_count = sum(item.get("status") in replayed_statuses for item in results)
    failed_case_count = sum(item.get("status") == "ERROR" for item in results)
    pool_available_cases = [
        item for item in results
        if item.get("historical_candidate_pool_status") in {"RECORDED", "RECORDED_EMPTY"}
    ]
    historical_true_candidate_readings = sum(
        item.get("historical_candidate_labels", {}).get("the law", 0) > 0
        for item in pool_available_cases
    )
    unavailable_pool_count = sum(
        item.get("historical_candidate_pool_status")
        in {"MISSING", "NULL", "INVALID_TYPE", "INVALID_ITEMS"}
        for item in results
    )
    current_refusals = sum(
        item.get("current_replay_reported") is False
        for item in results
        if item.get("status") in replayed_statuses
    )

    return {
        "schema": SCHEMA,
        "mode": "systematic_historical_candidate_pool_replay",
        "record": str(record_path),
        "record_sha256": source_digest,
        "source_revision": source_revision,
        "population_readings": sum(
            len(row.get("readings", [])) for row in record.get("rows", [])
        ),
        "sample_size_requested": sample_size,
        "sample_size_processed": processed_case_count,
        "sample_size_completed": replayed_case_count,
        "sample_size_failed": failed_case_count,
        "sample_size_historical_pool_unavailable": unavailable_pool_count,
        "shard": shard,
        "shards": shards,
        "development_not_a_result": True,
        "limitation": LIMITATION,
        "summary": {
            "case_statuses": dict(sorted(Counter(
                str(item.get("status")) for item in results
            ).items())),
            "trace_statuses": dict(sorted(trace_statuses.items())),
            "attribution_categories": dict(sorted(attribution_categories.items())),
            "historical_route_labels": dict(sorted(historical_route_labels.items())),
            "historical_candidate_labels": dict(sorted(candidate_labels.items())),
            "historical_empty_candidate_pools": sum(
                item.get("historical_candidate_pool_status") == "RECORDED_EMPTY"
                for item in results
            ),
            "historical_candidate_pools_unavailable": unavailable_pool_count,
            "historical_readings_with_recorded_errors": sum(
                bool(item.get("historical_reading_error")) for item in results
            ),
            "historical_pool_available_cases": len(pool_available_cases),
            "current_replay_actions": dict(sorted(current_actions.items())),
            "current_replay_law_labels": dict(sorted(current_law_labels.items())),
            "readings_with_historical_true_candidate": historical_true_candidate_readings,
            "historical_candidate_pool_recall_rate": round(
                historical_true_candidate_readings / len(pool_available_cases), 4
            ) if pool_available_cases else None,
            "current_true_law_reports": current_law_labels.get("the law", 0),
            "current_accurate_but_not_law_reports": current_law_labels.get(
                "accurate beyond its table", 0
            ),
            "current_wrong_reports": current_law_labels.get("wrong", 0),
            "current_refusals": current_refusals,
            "current_unscored": current_law_labels.get("UNSCORED", 0),
            "valid_complete_traces": sum(
                item.get("trace_status") == "VALID_COMPLETE" for item in results
            ),
        },
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=8)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args(argv)
    if not (len(args.source_revision) in (40, 64)
            and all(char in "0123456789abcdef" for char in args.source_revision)):
        parser.error("--source-revision must be a full lowercase Git SHA")
    if args.sample_size < 0:
        parser.error("--sample-size must be non-negative")
    output = args.out_dir / f"batch-{args.shard:02d}-of-{args.shards:02d}.json"
    if output.exists():
        parser.error(f"refusing to overwrite existing batch report: {output}")
    try:
        report = run_batch(
            args.record,
            source_revision=args.source_revision,
            output_dir=args.out_dir,
            sample_size=args.sample_size,
            shard=args.shard,
            shards=args.shards,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({
            "status": "INVALID_BATCH_INPUT",
            "error": f"{type(exc).__name__}: {exc}",
        }))
        return 2
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "sample_size_completed": report["sample_size_completed"],
        "summary": report["summary"],
        "output": str(output),
    }, indent=2))
    if report["sample_size_processed"] == 0:
        return 0
    return 0 if (
        report["sample_size_completed"] == report["sample_size_processed"]
        and report["summary"]["case_statuses"].get("ERROR", 0) == 0
        and report["summary"]["valid_complete_traces"] == report["sample_size_completed"]
    ) else 3


if __name__ == "__main__":
    raise SystemExit(main())
