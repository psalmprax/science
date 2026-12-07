"""Opt-in, observation-safe trace records and audits for scientific search diagnostics.

A SearchTrace stores candidate-lifecycle metadata, never raw input rows, target
values, measurements or prediction vectors. The discovery path decides what
metadata is emitted; the recorder enforces a second boundary against accidental
raw-observation fields. audit_search_trace checks lifecycle completeness and
reconstructs the exact ordered candidate pool presented to confirmation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


_FORBIDDEN_KEYS = {
    "x", "y", "devx", "devy", "poolx", "targets", "measurements",
    "predictions", "observations", "rawrows", "rawvalues", "rawtargets",
    "rawmeasurements", "rawobservations", "featurevalues", "featurematrix",
    "responsevalues", "targetvalues", "measurementvalues", "predictionvalues",
    "predictionvector", "inputvalues", "inputmatrix", "samplevalues",
    "samples", "rawdata", "measurementdata", "observationdata",
}
_RESERVED_FIELDS = {
    "schema_version", "run_id", "sequence", "event",
    "previous_event_sha256", "event_sha256",
}
_CANDIDATE_TERMINALS = {
    "candidate_parse_failed",
    "candidate_excluded",
    "candidate_deduplicated",
    "candidate_fit_failed",
    "candidate_mapping_failed",
    "candidate_selected_for_pool",
}


def _normal_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def _reject_raw_observations(value: Any, path: str = "fields", depth: int = 0) -> None:
    """Reject common raw-observation payload keys at any nesting depth."""
    if depth > 12:
        raise ValueError(f"search trace metadata nesting exceeds limit: {path}")
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = _normal_key(key)
            if name in _FORBIDDEN_KEYS:
                raise ValueError(f"search trace cannot record raw observation field: {path}.{key}")
            _reject_raw_observations(child, f"{path}.{key}", depth + 1)
    elif isinstance(value, (list, tuple)):
        if len(value) > 256:
            raise ValueError(f"search trace metadata list exceeds limit: {path}")
        for index, child in enumerate(value):
            _reject_raw_observations(child, f"{path}[{index}]", depth + 1)


def _json_safe(value: Any, path: str = "fields", depth: int = 0) -> Any:
    """Normalize scalar metadata for bounded JSON without serializing arrays."""
    if depth > 12:
        raise ValueError(f"search trace metadata nesting exceeds limit: {path}")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        if len(value) > 8192:
            raise ValueError(f"search trace metadata string exceeds limit: {path}")
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        if len(value) > 128:
            raise ValueError(f"search trace metadata object exceeds limit: {path}")
        return {
            str(key): _json_safe(child, f"{path}.{key}", depth + 1)
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        if len(value) > 256:
            raise ValueError(f"search trace metadata list exceeds limit: {path}")
        return [
            _json_safe(child, f"{path}[{index}]", depth + 1)
            for index, child in enumerate(value)
        ]
    if isinstance(value, Path):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item):
        scalar = item()
        if scalar is not value:
            return _json_safe(scalar, path, depth + 1)
    raise ValueError(f"search trace metadata is not a supported scalar/container: {path}")


class SearchTrace:
    """Append-only, sequence-numbered trace with optional JSONL persistence.

    Tracing is opt-in. The recorder has no access to the data arrays or
    measurement callback. The caller supplies only bounded metadata for each
    event. Event ordering is deterministic for deterministic execution;
    measured durations naturally vary between runs. Non-finite scalar
    diagnostics are represented as JSON null.
    """

    schema_version = 3

    def __init__(self, path: str | Path | None = None, *, run_id: str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        if self.path is not None and self.path.exists() and self.path.stat().st_size > 0:
            raise FileExistsError(
                f"trace path already contains events; use a fresh per-run file: {self.path}"
            )
        self.run_id = str(run_id) if run_id is not None else None
        self._sequence = 0
        self._previous_event_sha256 = "0" * 64
        self._events: list[dict[str, Any]] = []

    @property
    def events(self) -> list[dict[str, Any]]:
        """Return a deep copy so callers cannot mutate recorded nested fields."""
        return copy.deepcopy(self._events)

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Record one JSON-compatible event without raw observations."""
        if not isinstance(event, str) or not event.strip():
            raise ValueError("trace event name must be a non-empty string")
        reserved = _RESERVED_FIELDS.intersection(fields)
        if reserved:
            raise ValueError(f"search trace event cannot override reserved fields: {sorted(reserved)}")
        _reject_raw_observations(fields)
        safe_fields = _json_safe(fields)
        record: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "sequence": self._sequence,
            "event": event,
            "previous_event_sha256": self._previous_event_sha256,
            **safe_fields,
        }
        try:
            canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
            event_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            record["event_sha256"] = event_hash
            line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"search trace event is not JSON-safe: {type(exc).__name__}") from exc
        if len(line.encode("utf-8")) > 65536:
            raise ValueError("search trace event exceeds 65536-byte limit")
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        self._events.append(record)
        self._sequence += 1
        self._previous_event_sha256 = event_hash
        return copy.deepcopy(record)


def audit_search_trace(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit trace structure and reconstruct the ordered candidate pool.

    valid describes structural integrity. complete additionally requires a
    closed run, a terminal disposition for every received proposal, a
    consistent candidate-pool record, and one final confirmation outcome per
    candidate admitted to the pool. An interrupted but well-formed trace is
    therefore VALID_INCOMPLETE rather than being misreported as complete.
    """
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            errors.append(f"event[{index}] is not a mapping")
            continue
        copied = dict(event)
        try:
            _reject_raw_observations(copied, f"event[{index}]")
        except ValueError as exc:
            errors.append(str(exc))
        try:
            encoded = json.dumps(copied, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if len(encoded.encode("utf-8")) > 65536:
                errors.append(f"event[{index}] exceeds 65536-byte limit")
        except (TypeError, ValueError) as exc:
            errors.append(f"event[{index}] is not JSON-safe: {type(exc).__name__}")
        records.append(copied)

    if not records:
        return {
            "status": "INVALID", "valid": False, "complete": False,
            "event_count": 0, "errors": ["trace contains no events"], "warnings": [],
            "reconstructed_pool": [], "candidate_lifecycle": [],
        }

    sequences = [event.get("sequence") for event in records]
    if sequences != list(range(len(records))):
        errors.append("event sequence is not contiguous from zero")
    versions = {str(event.get("schema_version")) for event in records}
    if versions != {str(SearchTrace.schema_version)}:
        errors.append(f"schema versions do not match {SearchTrace.schema_version}: {sorted(versions)}")
    run_ids: set[str | None] = set()
    for index, event in enumerate(records):
        run_id = event.get("run_id")
        if run_id is not None and not isinstance(run_id, str):
            errors.append(f"event[{index}] run_id must be a string or null")
        else:
            run_ids.add(run_id)
    if len(run_ids) != 1:
        errors.append("trace contains multiple or invalid run_id values")

    expected_previous_hash = "0" * 64
    chain_verified = True
    for index, event in enumerate(records):
        if event.get("previous_event_sha256") != expected_previous_hash:
            errors.append(f"event[{index}] previous-event hash does not match the chain")
            chain_verified = False
        stored_hash = event.get("event_sha256")
        payload = {key: value for key, value in event.items() if key != "event_sha256"}
        try:
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            calculated_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        except (TypeError, ValueError):
            calculated_hash = ""
        if stored_hash != calculated_hash:
            errors.append(f"event[{index}] event hash does not match its payload")
            chain_verified = False
        expected_previous_hash = (
            stored_hash if isinstance(stored_hash, str) and len(stored_hash) == 64
            else calculated_hash
        )

    names = [event.get("event") for event in records]
    if names[0] != "run_started":
        errors.append("first event is not run_started")
    if names.count("run_started") != 1:
        errors.append("trace must contain exactly one run_started event")
    if names.count("search_completed") > 1:
        errors.append("trace contains multiple search_completed events")
    if "search_completed" in names and names[-1] != "search_completed":
        errors.append("search_completed is not the final event")
    run_closed = names[-1] == "search_completed"

    receipts: dict[tuple[str, str], dict[str, Any]] = {}
    terminals: dict[tuple[str, str], list[str]] = {}
    lifecycle: list[dict[str, Any]] = []
    for index, event in enumerate(records):
        event_name = event.get("event")
        if not isinstance(event_name, str):
            errors.append(f"event[{index}] event name must be a string")
            continue
        if event_name == "candidate_received":
            key = (str(event.get("proposer_id") or ""), str(event.get("candidate_id") or ""))
            if not key[1]:
                errors.append("candidate_received has no candidate_id")
            elif key in receipts:
                errors.append(f"duplicate candidate_received identity: {key[0]}:{key[1]}")
            else:
                receipts[key] = event
        if event_name in _CANDIDATE_TERMINALS:
            source_id = event.get("source_candidate_id") or event.get("candidate_id")
            if source_id is None:
                errors.append(f"{event_name} has no source_candidate_id/candidate_id")
                continue
            key = (str(event.get("proposer_id") or ""), str(source_id))
            terminals.setdefault(key, []).append(str(event_name))

    unresolved_receipts = []
    for key, receipt in receipts.items():
        terminal_events = terminals.get(key, [])
        lifecycle.append({
            "proposer_id": key[0],
            "source_candidate_id": key[1],
            "terminal_events": terminal_events,
            "formula": receipt.get("formula"),
        })
        if len(terminal_events) == 0:
            unresolved_receipts.append(f"{key[0]}:{key[1]}")
        elif len(terminal_events) > 1:
            errors.append(f"candidate has multiple terminal lifecycle events: {key[0]}:{key[1]}")

    if unresolved_receipts:
        warnings.append("proposals without terminal lifecycle event: " + ", ".join(unresolved_receipts))

    selected = [event for event in records if event.get("event") == "candidate_selected_for_pool"]
    ranks = [event.get("pool_rank") for event in selected]
    if any(not isinstance(rank, int) or isinstance(rank, bool) for rank in ranks):
        errors.append("candidate pool rank is not an integer")
        selected.sort(key=lambda event: event.get("pool_rank") if isinstance(event.get("pool_rank"), int) else -1)
    else:
        selected.sort(key=lambda event: event["pool_rank"])
    ranks = [event.get("pool_rank") for event in selected]
    if ranks != list(range(len(selected))):
        errors.append("candidate pool ranks are not unique contiguous zero-based indices")
    selected_ids = [event.get("candidate_id") for event in selected]
    if any(not isinstance(candidate_id, str) or not candidate_id for candidate_id in selected_ids):
        errors.append("candidate pool IDs must be non-empty strings")
    if len({str(candidate_id) for candidate_id in selected_ids}) != len(selected_ids):
        errors.append("candidate pool contains duplicate candidate IDs")
    reconstructed_pool = [
        {
            "pool_rank": event.get("pool_rank"),
            "candidate_id": event.get("candidate_id"),
            "source": event.get("source"),
            "source_candidate_id": event.get("source_candidate_id"),
            "proposer_id": event.get("proposer_id"),
            "formula": event.get("formula"),
        }
        for event in selected
    ]
    pool_events = [event for event in records if event.get("event") == "candidate_pool_finalized"]
    if len(pool_events) > 1:
        errors.append("trace contains multiple candidate_pool_finalized events")
    pool_finalized = len(pool_events) == 1
    if pool_finalized:
        pool_event = pool_events[0]
        if pool_event.get("candidate_count") != len(reconstructed_pool):
            errors.append("candidate_pool_finalized count does not match selected candidate events")
        recorded_ids = pool_event.get("candidate_ids")
        reconstructed_ids = [item["candidate_id"] for item in reconstructed_pool]
        if recorded_ids is not None and recorded_ids != reconstructed_ids:
            errors.append("candidate_pool_finalized IDs do not match reconstructed pool order")

    outcome_events = [event for event in records if event.get("event") == "candidate_final_outcome"]
    outcomes: dict[str, list[str]] = {}
    for event in outcome_events:
        candidate_id = event.get("candidate_id")
        if candidate_id is None:
            errors.append("candidate_final_outcome has no candidate_id")
            continue
        outcomes.setdefault(str(candidate_id), []).append(str(event.get("outcome")))
    for candidate_id, labels in outcomes.items():
        if len(labels) != 1:
            errors.append(f"candidate has multiple final outcomes: {candidate_id}")

    pool_ids = [str(item["candidate_id"]) for item in reconstructed_pool if item["candidate_id"] is not None]
    pool_id_set = set(pool_ids)
    missing_outcomes = [candidate_id for candidate_id in pool_ids if candidate_id not in outcomes]
    unresolved_outcomes = [
        candidate_id for candidate_id, labels in outcomes.items()
        if len(labels) == 1 and labels[0].startswith("unresolved_")
    ]
    extra_outcomes = [candidate_id for candidate_id in outcomes if candidate_id not in pool_id_set]
    if extra_outcomes:
        errors.append("final outcomes reference candidates outside the reconstructed pool: " + ", ".join(extra_outcomes))
    if missing_outcomes:
        warnings.append("pool candidates without final confirmation outcome: " + ", ".join(missing_outcomes))
    if unresolved_outcomes:
        warnings.append("pool candidates with unresolved final outcome: " + ", ".join(unresolved_outcomes))

    complete = (
        not errors and run_closed and pool_finalized and not unresolved_receipts
        and not missing_outcomes and not unresolved_outcomes
    )
    valid = not errors
    status = "INVALID" if not valid else ("VALID_COMPLETE" if complete else "VALID_INCOMPLETE")
    return {
        "status": status,
        "valid": valid,
        "complete": complete,
        "event_count": len(records),
        "chain_verified": chain_verified,
        "run_id": next(iter(run_ids)) if len(run_ids) == 1 else None,
        "candidate_proposals_received": len(receipts),
        "candidate_proposals_with_terminal_event": len(receipts) - len(unresolved_receipts),
        "candidate_pool_size": len(reconstructed_pool),
        "candidate_outcomes_recorded": sum(len(labels) == 1 for labels in outcomes.values()),
        "candidate_outcomes_missing": missing_outcomes,
        "candidate_outcomes_unresolved": unresolved_outcomes,
        "reconstructed_pool": reconstructed_pool,
        "candidate_lifecycle": lifecycle,
        "errors": errors,
        "warnings": warnings,
    }
