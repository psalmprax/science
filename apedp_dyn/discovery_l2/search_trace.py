"""Opt-in, observation-safe trace records and audits for scientific search diagnostics.

A SearchTrace stores candidate-lifecycle metadata, never raw input rows, target
values, measurements or prediction vectors. The discovery path decides what
metadata is emitted; the recorder enforces a second boundary against accidental
raw-observation fields. audit_search_trace checks lifecycle completeness and
reconstructs the exact ordered candidate pool presented to confirmation.
"""
from __future__ import annotations  # noqa: I001 - preserve the explicit standard-library import grouping below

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
    "responsevalues", "targetvalues", "measurementvalues", "predictionvalues", "rawx", "rawy", "rawz",
    "predictionvector", "inputvalues", "inputmatrix", "samplevalues",
    "samples", "rawdata", "measurementdata", "observationdata",
}
_RESERVED_FIELDS = {
    "schema_version", "run_id", "sequence", "event",
    "previous_event_sha256", "event_sha256",
}
_CANDIDATE_TERMINALS = {
    "candidate_parse_failed",
    "candidate_parse_succeeded_but_unmapped",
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
        if len(value) > 8192:
            raise ValueError(f"search trace metadata list exceeds 8192-item limit: {path}")
        for index, child in enumerate(value):
            _reject_raw_observations(child, f"{path}[{index}]", depth + 1)


def _finite_positive_number(value: Any) -> bool:
    """Return whether a JSON numeric value is finite and strictly positive."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        return False
    return math.isfinite(numeric) and numeric > 0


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
        if len(value) > 8192:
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

    schema_version = 4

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
        self.recording_error: str | None = None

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


def _pool_rank_sort_key(event: Mapping[str, Any]) -> int:
    rank = event.get("pool_rank")
    return rank if isinstance(rank, int) and not isinstance(rank, bool) else -1


def audit_search_trace(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit the trace chain, candidate lifecycles, confirmation designs and final pool.

    VALID_COMPLETE means the run is closed and every received proposal and
    every candidate admitted to confirmation has one auditable disposition.
    It does not mean that a candidate was scientifically correct. Row indices
    and hashes permit reconstruction with the separately held data.
    """
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            errors.append(f"event[{index}] is not a mapping")
            continue
        copied = dict(event)
        if any(not isinstance(key, str) for key in copied):
            errors.append(f"event[{index}] contains a non-string field name")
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
            "event_count": 0, "chain_verified": False,
            "errors": ["trace contains no events"], "warnings": [],
            "reconstructed_pool": [], "candidate_lifecycle": [],
            "confirmation_designs": {}, "stage_lifecycle": [],
            "stages_unresolved": [], "proposer_failures": [],
            "confirmation_stage_failures": [],
        }

    for index, event in enumerate(records):
        sequence = event.get("sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int):
            errors.append(f"event[{index}] sequence must be an integer")
        elif sequence != index:
            errors.append(f"event[{index}] sequence is not contiguous from zero")
        version = event.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int) or version != SearchTrace.schema_version:
            errors.append(f"event[{index}] schema_version must be {SearchTrace.schema_version}")
        name = event.get("event")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"event[{index}] event name must be a non-empty string")
        run_id = event.get("run_id")
        if run_id is not None and not isinstance(run_id, str):
            errors.append(f"event[{index}] run_id must be a string or null")

    run_ids = {
        event.get("run_id") for event in records
        if event.get("run_id") is None or isinstance(event.get("run_id"), str)
    }
    if len(run_ids) != 1:
        errors.append("trace contains multiple or invalid run_id values")
    unique_run_id = next(iter(run_ids)) if len(run_ids) == 1 else None
    run_id_replayable = isinstance(unique_run_id, str) and bool(unique_run_id.strip())
    if not run_id_replayable:
        warnings.append("run_id is absent; the trace cannot be uniquely identified or safely joined to an experiment record")

    expected_previous_hash = "0" * 64
    chain_verified = True
    for index, event in enumerate(records):
        previous = event.get("previous_event_sha256")
        if previous != expected_previous_hash:
            errors.append(f"event[{index}] previous-event hash does not match the chain")
            chain_verified = False
        stored_hash = event.get("event_sha256")
        if not isinstance(stored_hash, str) or re.fullmatch(r"[0-9a-f]{64}", stored_hash) is None:
            errors.append(f"event[{index}] event_sha256 is not a lowercase SHA-256 digest")
            chain_verified = False
        payload = {key: value for key, value in event.items() if key != "event_sha256"}
        try:
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            calculated_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        except (TypeError, ValueError):
            calculated_hash = ""
        if stored_hash != calculated_hash:
            errors.append(f"event[{index}] event hash does not match its payload")
            chain_verified = False
        expected_previous_hash = stored_hash if isinstance(stored_hash, str) else calculated_hash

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

    # Stage events are independently auditable. A failed stage is a valid
    # diagnostic record, but it cannot make an interrupted run complete.
    stage_contracts = {
        "first_pass": {"success": "first_pass_completed"},
        "first_pass_fit": {"success": "first_pass_fit_completed"},
        "proposer": {"success": "proposer_completed"},
        "experiment_ledger": {"success": "experiment_ledger_recorded"},
    }
    stage_starts: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    stage_successes: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    stage_failures: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    confirmation_stage_failures: list[tuple[int, dict[str, Any]]] = []
    for index, event in enumerate(records):
        event_name = event.get("event")
        if event_name == "stage_started":
            stage_name = event.get("stage")
            if not isinstance(stage_name, str) or stage_name not in stage_contracts:
                errors.append(f"event[{index}] stage_started has unknown stage {stage_name!r}")
                continue
            stage_starts.setdefault(stage_name, []).append((index, event))
        elif event_name == "stage_failed":
            stage_name = event.get("stage")
            if stage_name in ("exact_confirmation_measure", "contrast_confirmation"):
                confirmation_stage_failures.append((index, event))
                continue
            if not isinstance(stage_name, str) or stage_name not in stage_contracts:
                errors.append(f"event[{index}] stage_failed has unknown stage {stage_name!r}")
                continue
            stage_failures.setdefault(stage_name, []).append((index, event))
        else:
            for stage_name, contract in stage_contracts.items():
                if event_name == contract["success"]:
                    stage_successes.setdefault(stage_name, []).append((index, event))

    stage_lifecycle: list[dict[str, Any]] = []
    stages_unresolved: list[str] = []
    for stage_name in stage_contracts:
        starts = stage_starts.get(stage_name, [])
        successes = stage_successes.get(stage_name, [])
        failures = stage_failures.get(stage_name, [])
        if len(starts) > 1:
            errors.append(f"stage {stage_name!r} has multiple start events")
        if starts:
            start_index = starts[0][0]
            terminals = [*successes, *failures]
            before_start = [index for index, _event in terminals if index <= start_index]
            if before_start:
                errors.append(f"stage {stage_name!r} has a terminal event before its start")
            after_start = [(index, event) for index, event in terminals if index > start_index]
            if len(after_start) > 1:
                errors.append(f"stage {stage_name!r} has multiple terminal events")
            if not after_start:
                stages_unresolved.append(stage_name)
                warnings.append(f"stage {stage_name!r} started without a terminal event")
                stage_lifecycle.append({
                    "stage": stage_name, "status": "UNRESOLVED",
                    "start_sequence": starts[0][1].get("sequence"),
                    "terminal_sequence": None, "error_type": None,
                })
            else:
                terminal_index, terminal_event = after_start[0]
                terminal_name = terminal_event.get("event")
                is_failure = terminal_name == "stage_failed"
                stage_lifecycle.append({
                    "stage": stage_name,
                    "status": "FAILED" if is_failure else "COMPLETED",
                    "start_sequence": starts[0][1].get("sequence"),
                    "terminal_sequence": terminal_event.get("sequence"),
                    "error_type": terminal_event.get("error_type") if is_failure else None,
                })
        elif successes or failures:
            errors.append(f"stage {stage_name!r} has a terminal event without a start event")

    proposer_failures: list[dict[str, Any]] = []
    proposer_failed_events = [
        (index, event) for index, event in enumerate(records)
        if event.get("event") == "proposer_failed"
    ]
    proposer_stage_failures = stage_failures.get("proposer", [])
    if len(proposer_failed_events) > 1:
        errors.append("trace contains multiple proposer_failed events")
    for index, event in proposer_failed_events:
        proposer_id = event.get("proposer_id")
        error_type = event.get("error_type")
        if not isinstance(proposer_id, str) or not proposer_id.strip():
            errors.append(f"event[{index}] proposer_failed lacks proposer_id")
        if not isinstance(error_type, str) or not error_type.strip():
            errors.append(f"event[{index}] proposer_failed lacks error_type")
        matching_stage_failures = [
            (failure_index, failure_event)
            for failure_index, failure_event in proposer_stage_failures
            if failure_event.get("error_type") == error_type
            and failure_event.get("proposer_id") == proposer_id
            and failure_index > index
        ]
        if len(matching_stage_failures) != 1:
            errors.append("proposer_failed must pair with exactly one later stage_failed event")
        proposer_failures.append({
            "proposer_id": proposer_id if isinstance(proposer_id, str) else None,
            "error_type": error_type if isinstance(error_type, str) else None,
            "sequence": event.get("sequence"),
        })
    for index, event in proposer_stage_failures:
        paired = [
            (failure_index, failure_event)
            for failure_index, failure_event in proposer_failed_events
            if failure_event.get("proposer_id") == event.get("proposer_id")
            and failure_event.get("error_type") == event.get("error_type")
            and failure_index < index
        ]
        if len(paired) != 1:
            errors.append(f"event[{index}] proposer stage_failed lacks one matching proposer_failed event")

    run_event = records[0]
    required_provenance = (
        "row_count", "input_names", "input_count", "noise_model", "seed",
        "confirmation_budget_rows", "candidate_limit", "run_budget_policy",
        "development_data_sha256",
        "first_pass_grammar_sha256", "first_pass_grammar", "search_implementation_sha256",
        "trace_implementation_sha256", "confirmation_pool_row_count",
        "confirmation_pool_column_count", "confirmation_pool_sha256",
        "dataset_id", "split_id", "dataset_version", "source_revision",
        "runtime_python", "runtime_platform", "runtime_numpy", "runtime_pandas",
        "runtime_scipy", "runtime_sympy",
    )
    missing_provenance = [key for key in required_provenance if key not in run_event or run_event.get(key) is None]
    proposer_configured = run_event.get("proposer_type") is not None
    if proposer_configured and (
        not isinstance(run_event.get("proposer_id"), str)
        or not run_event.get("proposer_id", "").strip()
        or run_event.get("proposer_implementation_sha256") is None
    ):
        missing_provenance.append("proposer_implementation_sha256")

    proposer_manifest_complete = not proposer_configured
    if proposer_configured:
        manifest = run_event.get("proposer_component_manifest")
        if not isinstance(manifest, Mapping):
            missing_provenance.append("proposer_component_manifest")
        else:
            if manifest.get("schema") != "apedp.search-proposer-components/v1":
                errors.append("proposer_component_manifest has an unknown schema")
            manifest_complete = manifest.get("complete")
            if not isinstance(manifest_complete, bool):
                errors.append("proposer_component_manifest.complete must be boolean")
            components = manifest.get("components")
            if not isinstance(components, list) or not components or len(components) > 64:
                errors.append("proposer_component_manifest.components must contain 1 to 64 entries")
                components = []
            component_paths: set[str] = set()
            implementation_count = 0
            for index, component in enumerate(components):
                if not isinstance(component, Mapping):
                    errors.append(f"proposer component {index} must be an object")
                    continue
                path = component.get("path")
                if not isinstance(path, str) or not path.strip() or path in component_paths:
                    errors.append(f"proposer component {index} has a missing or duplicate path")
                    continue
                alias_of = component.get("alias_of")
                if alias_of is not None:
                    if not isinstance(alias_of, str) or alias_of not in component_paths:
                        errors.append(f"proposer component {index} has an invalid alias target")
                    component_paths.add(path)
                    continue
                component_paths.add(path)
                implementation_count += 1
                component_type = component.get("component_type")
                component_hash = component.get("implementation_sha256")
                configuration = component.get("configuration")
                if not isinstance(component_type, str) or not component_type.strip():
                    errors.append(f"proposer component {index} lacks component_type")
                valid_component_hash = (
                    isinstance(component_hash, str)
                    and re.fullmatch(r"[0-9a-f]{64}", component_hash) is not None
                )
                if not valid_component_hash and (
                    manifest_complete is True or component_hash is not None
                ):
                    errors.append(f"proposer component {index} lacks a valid implementation_sha256")
                if not isinstance(configuration, Mapping) or len(configuration) > 64:
                    errors.append(f"proposer component {index} configuration must be a bounded object")
            declared_count = manifest.get("component_count")
            if (
                isinstance(declared_count, bool)
                or not isinstance(declared_count, int)
                or declared_count != implementation_count
            ):
                errors.append("proposer_component_manifest.component_count does not match its components")
            try:
                canonical_manifest = json.dumps(
                    manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
                calculated_manifest_hash = hashlib.sha256(
                    canonical_manifest.encode("utf-8")
                ).hexdigest()
                if calculated_manifest_hash != run_event.get("proposer_implementation_sha256"):
                    errors.append("proposer component manifest hash does not match proposer_implementation_sha256")
            except (TypeError, ValueError):
                errors.append("proposer component manifest is not canonical JSON")
            proposer_manifest_complete = manifest_complete is True
            if not proposer_manifest_complete:
                missing_provenance.append("proposer_component_manifest.complete")
    first_pass_grammar = run_event.get("first_pass_grammar")
    if isinstance(first_pass_grammar, Mapping):
        for operator_field in ("binary_operators", "unary_operators"):
            operators = first_pass_grammar.get(operator_field)
            if (
                not isinstance(operators, list)
                or not all(isinstance(operator, str) and operator for operator in operators)
                or len(operators) != len(set(operators))
            ):
                errors.append(f"run_started first_pass_grammar.{operator_field} must be a unique string list")
        max_complexity = first_pass_grammar.get("max_complexity")
        if (
            isinstance(max_complexity, bool)
            or not isinstance(max_complexity, int)
            or max_complexity < 1
        ):
            errors.append("run_started first_pass_grammar.max_complexity must be a positive integer")
        if first_pass_grammar.get("implementation_sha256") != run_event.get("first_pass_grammar_sha256"):
            errors.append("first_pass_grammar implementation hash does not match first_pass_grammar_sha256")
    else:
        errors.append("run_started first_pass_grammar must be an object")

    for key in (
        "development_data_sha256", "first_pass_grammar_sha256",
        "search_implementation_sha256", "trace_implementation_sha256",
        "confirmation_pool_sha256", "proposer_implementation_sha256",
    ):
        value = run_event.get(key)
        if value is not None and (not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None):
            errors.append(f"run_started {key} is not a lowercase SHA-256 digest")
    if missing_provenance:
        warnings.append("run provenance fields missing: " + ", ".join(missing_provenance))
    input_names = run_event.get("input_names")
    input_count = run_event.get("input_count")
    row_count = run_event.get("row_count")
    pool_rows = run_event.get("confirmation_pool_row_count")
    pool_columns = run_event.get("confirmation_pool_column_count")
    if not isinstance(input_names, list) or not all(isinstance(name, str) for name in input_names):
        errors.append("run_started input_names must be a list of strings")
    elif isinstance(input_count, bool) or not isinstance(input_count, int) or input_count != len(input_names):
        errors.append("run_started input_count does not match input_names")
    if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 1:
        errors.append("run_started row_count must be a positive integer")
    budget_policy = run_event.get("run_budget_policy")
    cpu_budget = run_event.get("run_budget_cpu_seconds")
    wall_budget = run_event.get("run_budget_wall_seconds")
    if budget_policy not in ("bounded", "declared_unenforced", "caller_unspecified"):
        errors.append(
            "run_started run_budget_policy must be bounded, declared_unenforced or caller_unspecified"
        )
    for field_name, field_value in (("run_budget_cpu_seconds", cpu_budget), ("run_budget_wall_seconds", wall_budget)):
        if field_value is not None and not _finite_positive_number(field_value):
            errors.append(f"run_started {field_name} must be a finite positive number or null")
    if budget_policy in ("bounded", "declared_unenforced") and cpu_budget is None and wall_budget is None:
        errors.append(f"{budget_policy} run budget has no CPU or wall-clock limit")
    if budget_policy == "caller_unspecified" and (cpu_budget is not None or wall_budget is not None):
        errors.append("caller_unspecified run budget cannot contain explicit limits")
    # Legacy bounded traces remain readable, but a declared limit is replayable
    # only when an enforcing runner provides verified enforcement evidence.
    run_budget_replayable = budget_policy == "caller_unspecified"
    if budget_policy in ("bounded", "declared_unenforced"):
        warnings.append(
            "CPU/wall limit was declared but main_search does not enforce it; "
            "no enforcement evidence is present, so the trace is valid but not "
            "replayable as a bounded run"
        )
    if isinstance(input_count, int) and not isinstance(input_count, bool) and isinstance(pool_columns, int) and not isinstance(pool_columns, bool) and pool_columns != input_count:
        errors.append("confirmation pool column count does not match input_count")
    for field_name, field_value in (("confirmation_pool_row_count", pool_rows), ("confirmation_pool_column_count", pool_columns)):
        if isinstance(field_value, bool) or not isinstance(field_value, int) or field_value < 0:
            errors.append(f"run_started {field_name} must be a non-negative integer")
        elif field_value > (1 << 63) - 1:
            errors.append(f"run_started {field_name} exceeds signed 64-bit index range")
    dataset_id = run_event.get("dataset_id")
    split_id = run_event.get("split_id")
    dataset_version = run_event.get("dataset_version")
    source_revision = run_event.get("source_revision")
    pool_hash = run_event.get("confirmation_pool_sha256")
    if source_revision is not None and (
        not isinstance(source_revision, str)
        or re.fullmatch(r"[0-9a-f]{7,64}", source_revision) is None
    ):
        errors.append("source_revision must be a hexadecimal Git revision")
    proposer_id_value = run_event.get("proposer_id")
    proposer_hash_value = run_event.get("proposer_implementation_sha256")
    proposer_identity_replayable = (
        isinstance(proposer_id_value, str)
        and bool(proposer_id_value.strip())
        and isinstance(proposer_hash_value, str)
        and re.fullmatch(r"[0-9a-f]{64}", proposer_hash_value) is not None
        and proposer_manifest_complete
    )
    replayable = (
        not missing_provenance
        and isinstance(dataset_id, str) and bool(dataset_id.strip())
        and isinstance(split_id, str) and bool(split_id.strip())
        and isinstance(dataset_version, str) and bool(dataset_version.strip())
        and isinstance(source_revision, str) and bool(source_revision.strip())
        and isinstance(pool_hash, str) and re.fullmatch(r"[0-9a-f]{64}", pool_hash) is not None
        and run_id_replayable
        and run_budget_replayable
        and (not proposer_configured or proposer_identity_replayable)
    )
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        warnings.append("dataset_id is absent; the development-data fingerprint alone does not identify a source dataset")
    if not isinstance(split_id, str) or not split_id.strip():
        warnings.append("split_id is absent; the trace cannot identify a named data split")
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        warnings.append("dataset_version is absent")
    if not isinstance(source_revision, str) or not source_revision.strip():
        warnings.append("source_revision is absent; source hashes alone do not identify a repository commit")
    if not isinstance(pool_hash, str):
        warnings.append("confirmation-pool fingerprint is missing")

    receipts: dict[tuple[str, str], tuple[dict[str, Any], int]] = {}
    candidate_terminal_events_by_identity: dict[
        tuple[str, str], list[tuple[str, int, dict[str, Any]]]
    ] = {}
    lifecycle: list[dict[str, Any]] = []
    for index, event in enumerate(records):
        event_name = event.get("event")
        if event_name == "candidate_received":
            proposer_id = event.get("proposer_id")
            candidate_id = event.get("source_candidate_id") or event.get("candidate_id")
            if not isinstance(proposer_id, str) or not isinstance(candidate_id, str) or not candidate_id:
                errors.append(f"event[{index}] candidate_received lacks valid proposer/candidate identity")
                continue
            candidate_identity = (proposer_id, candidate_id)
            if candidate_identity in receipts:
                errors.append(
                    f"duplicate candidate_received identity: {candidate_identity[0]}:{candidate_identity[1]}"
                )
            else:
                receipts[candidate_identity] = (event, index)
        if isinstance(event_name, str) and event_name in _CANDIDATE_TERMINALS:
            proposer_id = event.get("proposer_id")
            source_id = event.get("source_candidate_id") or event.get("candidate_id")
            if not isinstance(proposer_id, str) or source_id is None:
                errors.append(f"event[{index}] {event_name} has no valid proposer/source identity")
                continue
            candidate_identity = (proposer_id, str(source_id))
            candidate_terminal_events_by_identity.setdefault(candidate_identity, []).append(
                (str(event_name), index, event)
            )

    unresolved_receipts: list[str] = []
    selected_events = [event for event in records if event.get("event") == "candidate_selected_for_pool"]
    for candidate_identity, (receipt, receipt_index) in receipts.items():
        terminal_events = candidate_terminal_events_by_identity.get(candidate_identity, [])
        if len(terminal_events) == 0:
            unresolved_receipts.append(f"{candidate_identity[0]}:{candidate_identity[1]}")
        elif len(terminal_events) > 1:
            errors.append(
                "candidate has multiple terminal lifecycle events: "
                f"{candidate_identity[0]}:{candidate_identity[1]}"
            )
        else:
            _terminal_name, terminal_index, _terminal_event = terminal_events[0]
            if terminal_index <= receipt_index:
                errors.append(
                    "candidate terminal event precedes candidate_received: "
                    f"{candidate_identity[0]}:{candidate_identity[1]}"
                )
        lifecycle.append({
            "proposer_id": candidate_identity[0],
            "source_candidate_id": candidate_identity[1],
            "formula": receipt.get("formula"),
            "terminal_events": [item[0] for item in terminal_events],
            "pool_candidate_id": (
                terminal_events[0][2].get("candidate_id")
                if len(terminal_events) == 1
                and terminal_events[0][0] == "candidate_selected_for_pool"
                else None
            ),
        })
    if unresolved_receipts:
        warnings.append("proposals without terminal lifecycle event: " + ", ".join(unresolved_receipts))

    for index, event in enumerate(selected_events):
        source = event.get("source")
        if source == "search":
            candidate_identity = (
                str(event.get("proposer_id") or ""),
                str(event.get("source_candidate_id") or ""),
            )
            candidate_receipt_entry = receipts.get(candidate_identity)
            if candidate_receipt_entry is None:
                errors.append(
                    f"pool candidate at event[{index}] has no matching received proposal: "
                    f"{candidate_identity[0]}:{candidate_identity[1]}"
                )
            else:
                matching = [
                    item for item in candidate_terminal_events_by_identity.get(candidate_identity, [])
                    if item[0] == "candidate_selected_for_pool"
                    and item[2].get("candidate_id") == event.get("candidate_id")
                    and item[2].get("pool_rank") == event.get("pool_rank")
                    and item[1] > candidate_receipt_entry[1]
                ]
                if len(matching) != 1:
                    errors.append(f"pool candidate at event[{index}] has no unique matching lifecycle terminal")
        elif source == "first_pass":
            if event.get("source_candidate_id") != "first_pass":
                errors.append(f"first-pass candidate at event[{index}] has invalid source_candidate_id")
            candidate_identity = ("first_pass", "first_pass")
            candidate_receipt_entry = receipts.get(candidate_identity)
            if candidate_receipt_entry is None:
                errors.append(f"first-pass pool candidate at event[{index}] has no candidate_received event")
            else:
                matching = [
                    item for item in candidate_terminal_events_by_identity.get(candidate_identity, [])
                    if item[0] == "candidate_selected_for_pool"
                    and item[2].get("candidate_id") == event.get("candidate_id")
                    and item[2].get("pool_rank") == event.get("pool_rank")
                    and item[1] > candidate_receipt_entry[1]
                ]
                if len(matching) != 1:
                    errors.append(f"first-pass pool candidate at event[{index}] has no unique lifecycle terminal")
        else:
            errors.append(f"pool candidate at event[{index}] has unknown source {source!r}")

    ranks = [event.get("pool_rank") for event in selected_events]
    if any(isinstance(rank, bool) or not isinstance(rank, int) for rank in ranks):
        errors.append("candidate pool rank is not an integer")
        selected_events.sort(key=_pool_rank_sort_key)
    else:
        selected_events.sort(key=lambda event: event["pool_rank"])
    ranks = [event.get("pool_rank") for event in selected_events]
    if ranks != list(range(len(selected_events))):
        errors.append("candidate pool ranks are not unique contiguous zero-based indices")
    selected_ids = [event.get("candidate_id") for event in selected_events]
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
            "formula_size": event.get("formula_size"),
            "parameter_count": event.get("parameter_count"),
            "development_relative_error": event.get("development_relative_error"),
        }
        for event in selected_events
    ]
    pool_events = [(index, event) for index, event in enumerate(records) if event.get("event") == "candidate_pool_finalized"]
    if len(pool_events) > 1:
        errors.append("trace contains multiple candidate_pool_finalized events")
    pool_finalized = len(pool_events) == 1
    pool_index = pool_events[0][0] if pool_finalized else None
    if pool_finalized:
        pool_event = pool_events[0][1]
        count = pool_event.get("candidate_count")
        if isinstance(count, bool) or not isinstance(count, int) or count != len(reconstructed_pool):
            errors.append("candidate_pool_finalized count does not match selected candidate events")
        recorded_ids = pool_event.get("candidate_ids")
        reconstructed_ids = [item["candidate_id"] for item in reconstructed_pool]
        if not isinstance(recorded_ids, list) or recorded_ids != reconstructed_ids:
            errors.append("candidate_pool_finalized IDs do not match reconstructed pool order")
        if pool_index is not None and any(
            index > pool_index
            for index, event in enumerate(records)
            if event.get("event") == "candidate_selected_for_pool"
        ):
            errors.append("candidate pool selection event occurs after candidate_pool_finalized")
    else:
        warnings.append("candidate_pool_finalized event is missing")

    terminal_outcomes = {
        "selected", "selected_exact", "survivor_after_contrast",
        "equivalent_exact", "equivalent_after_contrast",
        "exact_refuted", "not_compared_exact_candidate_passed",
        "eliminated_by_contrast", "not_comparable_on_pool",
        "rejected_by_global_fit_check", "rejected_by_adequacy",
        "confirmation_unavailable", "unresolved_equivalent_after_global_fit_refusal",
        "unresolved_contrast_disposition", "unresolved_missing_outcome",
    }
    outcomes: dict[str, list[str]] = {}
    selected_flags: dict[str, list[bool]] = {}
    for index, event in enumerate(records):
        if event.get("event") != "candidate_final_outcome":
            continue
        candidate_id, outcome = event.get("candidate_id"), event.get("outcome")
        if not isinstance(candidate_id, str) or not candidate_id:
            errors.append(f"event[{index}] candidate_final_outcome has no valid candidate_id")
            continue
        if not isinstance(outcome, str) or outcome not in terminal_outcomes:
            errors.append(f"event[{index}] has unknown candidate outcome {outcome!r}")
        if pool_index is not None and index <= pool_index:
            errors.append(f"candidate_final_outcome for {candidate_id} precedes candidate_pool_finalized")
        if run_closed and index >= len(records) - 1:
            errors.append(f"candidate_final_outcome for {candidate_id} is not before search_completed")
        outcomes.setdefault(candidate_id, []).append(str(outcome))
        flag = event.get("selected")
        if not isinstance(flag, bool):
            errors.append(f"event[{index}] selected flag must be boolean")
        else:
            selected_flags.setdefault(candidate_id, []).append(flag)

    pool_ids = [str(item["candidate_id"]) for item in reconstructed_pool if item["candidate_id"] is not None]
    pool_id_set = set(pool_ids)
    missing_outcomes = [candidate_id for candidate_id in pool_ids if candidate_id not in outcomes]
    for candidate_id, labels in outcomes.items():
        if len(labels) != 1:
            errors.append(f"candidate has multiple final outcomes: {candidate_id}")
    extra_outcomes = [candidate_id for candidate_id in outcomes if candidate_id not in pool_id_set]
    if extra_outcomes:
        errors.append("final outcomes reference candidates outside the reconstructed pool: " + ", ".join(extra_outcomes))
    if missing_outcomes:
        warnings.append("pool candidates without final confirmation outcome: " + ", ".join(missing_outcomes))
    unresolved_outcomes = [
        candidate_id for candidate_id, labels in outcomes.items()
        if len(labels) == 1 and (
            labels[0].startswith("unresolved_") or labels[0] == "confirmation_unavailable"
        )
    ]
    if unresolved_outcomes:
        warnings.append("pool candidates with unresolved final outcome: " + ", ".join(unresolved_outcomes))

    if run_closed:
        selected_result = records[-1].get("selected_candidate_id")
        if selected_result is not None and selected_result not in pool_id_set:
            errors.append("search_completed selected_candidate_id is outside reconstructed pool")
        true_flags = [candidate_id for candidate_id, flags in selected_flags.items() if flags == [True]]
        outcome_selected = [
            candidate_id for candidate_id, labels in outcomes.items()
            if labels == ["selected"] or labels == ["selected_exact"]
            or labels == ["survivor_after_contrast"]
        ]
        if selected_result is not None and true_flags != [selected_result]:
            errors.append("selected flags do not match search_completed selected_candidate_id")
        if selected_result is None and true_flags:
            errors.append("candidate is marked selected although search_completed has no selected candidate")
        if selected_result is not None and outcome_selected != [selected_result]:
            errors.append("selected final disposition does not match search_completed selected_candidate_id")
        if selected_result is None and outcome_selected:
            errors.append("a candidate has a selected final disposition but search_completed has no selected candidate")

    confirmation_designs: dict[str, Any] = {}
    exact_starts = [(i, e) for i, e in enumerate(records) if e.get("event") == "exact_confirmation_started"]
    exact_completions = [(i, e) for i, e in enumerate(records) if e.get("event") == "exact_confirmation_completed"]
    if len(exact_starts) > 1 or len(exact_completions) > 1:
        errors.append("trace contains multiple exact confirmation start/completion events")
    if exact_starts:
        start_event = exact_starts[0][1]
        rows = start_event.get("row_indices")
        if not isinstance(rows, list) or any(isinstance(row, bool) or not isinstance(row, int) or row < 0 for row in rows):
            errors.append("exact confirmation row_indices must be a list of non-negative integers")
        else:
            if len(set(rows)) != len(rows):
                errors.append("exact confirmation row_indices contain duplicates")
            if any(row > (1 << 63) - 1 for row in rows):
                errors.append("exact confirmation row_indices exceed signed 64-bit range")
            if isinstance(pool_rows, int) and any(row >= pool_rows for row in rows):
                errors.append("exact confirmation row_indices exceed the confirmation pool")
            if not any(row > (1 << 63) - 1 for row in rows):
                packed = b"".join(int(row).to_bytes(8, "little", signed=True) for row in rows)
            else:
                packed = b""
            calculated = hashlib.sha256(packed).hexdigest()
            if start_event.get("design_sha256") != calculated:
                errors.append("exact confirmation design hash does not match row_indices")
            if start_event.get("rows_read") != len(rows):
                errors.append("exact confirmation rows_read does not match row_indices")
            confirmation_designs["exact"] = {"row_indices": rows, "design_sha256": calculated}
        if exact_completions:
            completed = exact_completions[0][1]
            if completed.get("design_sha256") != start_event.get("design_sha256"):
                errors.append("exact confirmation start/completion design hashes differ")
            if completed.get("rows_read") != start_event.get("rows_read"):
                errors.append("exact confirmation start/completion row counts differ")
        elif run_closed:
            warnings.append("exact confirmation started but no completion event was recorded")
    elif exact_completions:
        errors.append("exact confirmation completion exists without a start event")

    batches = [(i, e) for i, e in enumerate(records) if e.get("event") == "contrast_measurement_batch"]
    contrast_starts = [(i, e) for i, e in enumerate(records) if e.get("event") == "contrast_started"]
    contrast_unavailable = [(i, e) for i, e in enumerate(records) if e.get("event") == "contrast_unavailable"]
    contrast_completions = [(i, e) for i, e in enumerate(records) if e.get("event") == "contrast_completed"]
    if len(contrast_starts) > 1:
        errors.append("trace contains multiple contrast_started events")
    if len(contrast_completions) > 1:
        errors.append("trace contains multiple contrast_completed events")
    if len(contrast_unavailable) > 1:
        errors.append("trace contains multiple contrast_unavailable events")
    if len(confirmation_stage_failures) > 1:
        errors.append("trace contains multiple contrast_confirmation stage failures")
    for failure_index, failure_event in confirmation_stage_failures:
        failed_stage = failure_event.get("stage")
        failure_type = failure_event.get("error_type")
        if not isinstance(failure_type, str) or not failure_type.strip():
            errors.append(f"event[{failure_index}] {failed_stage} stage_failed lacks error_type")
        if failed_stage == "contrast_confirmation":
            if not contrast_starts or failure_index <= contrast_starts[0][0]:
                errors.append(f"event[{failure_index}] contrast_confirmation stage_failed has no preceding contrast_started")
            if contrast_completions or contrast_unavailable:
                errors.append("contrast_confirmation stage_failed conflicts with a terminal contrast event")
        elif failed_stage == "exact_confirmation_measure":
            exact_start_indices = [
                index for index, event in enumerate(records)
                if event.get("event") == "exact_confirmation_started"
            ]
            exact_completion_indices = [
                index for index, event in enumerate(records)
                if event.get("event") == "exact_confirmation_completed"
            ]
            if not exact_start_indices or failure_index <= exact_start_indices[0]:
                errors.append(f"event[{failure_index}] exact_confirmation_measure stage_failed has no preceding exact_confirmation_started")
            if exact_completion_indices:
                errors.append("exact_confirmation_measure stage_failed conflicts with exact_confirmation_completed")
    if contrast_unavailable and (batches or contrast_completions):
        errors.append("contrast is marked unavailable despite recorded measurements or completion")
    if contrast_starts and contrast_unavailable and contrast_unavailable[0][0] <= contrast_starts[0][0]:
        errors.append("contrast_unavailable does not follow contrast_started")
    if (batches or contrast_completions or contrast_unavailable) and len(contrast_starts) != 1:
        errors.append("contrast measurement/completion is not paired with exactly one contrast_started event")
    if contrast_starts and contrast_completions and contrast_completions[0][0] <= contrast_starts[0][0]:
        errors.append("contrast_completed does not follow contrast_started")
    if contrast_starts and not contrast_completions and not contrast_unavailable and run_closed:
        warnings.append("contrast_started has no terminal completion or unavailable event")
    all_contrast_rows: list[int] = []
    exact_rows = list(confirmation_designs.get("exact", {}).get("row_indices", []))
    unique_measurement_rows = list(dict.fromkeys(exact_rows))
    batch_indices = [event.get("batch_index") for _index, event in batches]
    if any(isinstance(batch, bool) or not isinstance(batch, int) for batch in batch_indices):
        errors.append("contrast batch_index must be an integer")
    elif batch_indices != list(range(len(batch_indices))):
        errors.append("contrast batch_index values must be contiguous and ordered from zero")
    if contrast_completions and any(index >= contrast_completions[0][0] for index, _event in batches):
        errors.append("contrast measurement batch occurs after contrast_completed")
    for index, event in batches:
        rows = event.get("row_indices")
        if not isinstance(rows, list) or not rows or any(isinstance(row, bool) or not isinstance(row, int) or row < 0 for row in rows):
            errors.append(f"event[{index}] contrast_measurement_batch has invalid row_indices")
            continue
        if len(set(rows)) != len(rows):
            errors.append(f"event[{index}] contrast_measurement_batch has duplicate row_indices")
        if any(row > (1 << 63) - 1 for row in rows):
            errors.append(f"event[{index}] contrast_measurement_batch row index exceeds signed 64-bit range")
        if isinstance(pool_rows, int) and any(row >= pool_rows for row in rows):
            errors.append(f"event[{index}] contrast_measurement_batch row index exceeds the confirmation pool")
        overlap = set(all_contrast_rows).intersection(rows)
        if overlap:
            errors.append("contrast confirmation re-requests rows already used by its own design")
        all_contrast_rows.extend(rows)

        newly = event.get("newly_measured_row_indices")
        if not isinstance(newly, list) or any(
            isinstance(row, bool) or not isinstance(row, int) or row < 0 for row in newly
        ):
            errors.append(f"event[{index}] contrast_measurement_batch has invalid newly_measured_row_indices")
            continue
        if len(set(newly)) != len(newly):
            errors.append(f"event[{index}] newly_measured_row_indices contain duplicates")
        if not set(newly).issubset(set(rows)):
            errors.append(f"event[{index}] newly measured rows are not a subset of requested design rows")
        # Exact-fit and contrast are independent confirmation phases. A row
        # may be consumed once by each phase; only duplicate requests within
        # the contrast design itself are rejected above. Keep this list as the
        # union of row identities, not a count of measurement operations.
        for row in newly:
            if row not in unique_measurement_rows:
                unique_measurement_rows.append(row)

    if batches:
        if any(row > (1 << 63) - 1 for row in all_contrast_rows):
            calculated = ""
        else:
            packed = b"".join(int(row).to_bytes(8, "little", signed=True) for row in all_contrast_rows)
            calculated = hashlib.sha256(packed).hexdigest()
        confirmation_designs["contrast"] = {
            "row_indices": all_contrast_rows,
            "design_sha256": calculated,
            "batch_count": len(batches),
        }
        if contrast_completions:
            completed = contrast_completions[0][1]
            if completed.get("design_sha256") != calculated:
                errors.append("contrast design hash does not match recorded measurement row batches")
            if completed.get("rows_read") != len(all_contrast_rows):
                errors.append("contrast rows_read does not match recorded measurement row batches")
        elif run_closed:
            warnings.append("contrast measurement rows were recorded without contrast_completed")
    elif contrast_completions and contrast_completions[0][1].get("rows_read", 0):
        errors.append("contrast completed with rows read but no measurement row-index batches were recorded")

    measurement_reads_by_phase = {
        "exact_confirmation": len(exact_rows),
        "contrast_confirmation": len(all_contrast_rows),
    }
    measurement_row_reads_total = sum(measurement_reads_by_phase.values())
    if run_closed:
        recorded_rows_read = records[-1].get("rows_read")
        if recorded_rows_read is not None and recorded_rows_read != measurement_row_reads_total:
            errors.append(
                "search_completed rows_read does not equal the sum of exact and contrast phase reads"
            )

    # Confirmation chronology is part of the evidence. A valid hash chain
    # alone must not allow a disposition recorded before the referee finished.
    exact_start_index = exact_starts[0][0] if exact_starts else None
    exact_completion_index = exact_completions[0][0] if exact_completions else None
    contrast_start_index = contrast_starts[0][0] if contrast_starts else None
    contrast_completion_index = contrast_completions[0][0] if contrast_completions else None
    contrast_unavailable_index = contrast_unavailable[0][0] if contrast_unavailable else None
    contrast_skipped_events = [
        (index, event) for index, event in enumerate(records)
        if event.get("event") == "contrast_skipped"
    ]
    if len(contrast_skipped_events) > 1:
        errors.append("trace contains multiple contrast_skipped events")

    if exact_start_index is not None:
        if pool_index is None or exact_start_index <= pool_index:
            errors.append("exact confirmation must start after candidate_pool_finalized")
        exact_candidate_ids = exact_starts[0][1].get("candidate_ids")
        if (
            not isinstance(exact_candidate_ids, list)
            or not exact_candidate_ids
            or not all(isinstance(candidate_id, str) and candidate_id for candidate_id in exact_candidate_ids)
        ):
            errors.append("exact confirmation candidate_ids must be a non-empty list of candidate IDs")
        elif len(set(exact_candidate_ids)) != len(exact_candidate_ids):
            errors.append("exact confirmation candidate_ids contain duplicates")
        elif not set(exact_candidate_ids).issubset(pool_id_set):
            errors.append("exact confirmation references candidates outside the reconstructed pool")
        exact_budget = run_event.get("confirmation_budget_rows")
        exact_confirmation_row_indices = exact_starts[0][1].get("row_indices")
        if (
            isinstance(exact_budget, int) and not isinstance(exact_budget, bool)
            and isinstance(exact_confirmation_row_indices, list)
            and len(exact_confirmation_row_indices) > exact_budget
        ):
            errors.append("exact confirmation row count exceeds confirmation_budget_rows")
    if exact_completion_index is not None and (
        exact_start_index is None or exact_completion_index <= exact_start_index
    ):
        errors.append("exact confirmation completion must follow its start event")

    if contrast_start_index is not None:
        if pool_index is None or contrast_start_index <= pool_index:
            errors.append("contrast confirmation must start after candidate_pool_finalized")
        contrast_candidate_ids = contrast_starts[0][1].get("candidate_ids")
        if (
            not isinstance(contrast_candidate_ids, list)
            or not contrast_candidate_ids
            or not all(isinstance(candidate_id, str) and candidate_id for candidate_id in contrast_candidate_ids)
        ):
            errors.append("contrast_started candidate_ids must be a non-empty list of candidate IDs")
        elif len(set(contrast_candidate_ids)) != len(contrast_candidate_ids):
            errors.append("contrast_started candidate_ids contain duplicates")
        elif not set(contrast_candidate_ids).issubset(pool_id_set):
            errors.append("contrast_started references candidates outside the reconstructed pool")
        if contrast_skipped_events:
            errors.append("trace contains contrast_skipped as well as a started contrast confirmation")
        if exact_start_index is not None and (
            exact_completion_index is None or contrast_start_index <= exact_completion_index
        ):
            errors.append("contrast confirmation must follow completed exact confirmation")
    elif run_closed and len(contrast_skipped_events) != 1:
        errors.append("closed search without contrast_started must contain exactly one contrast_skipped event")

    if contrast_skipped_events:
        skipped_index = contrast_skipped_events[0][0]
        if pool_index is None or skipped_index <= pool_index:
            errors.append("contrast_skipped must follow candidate_pool_finalized")
        if exact_start_index is not None and (
            exact_completion_index is None or skipped_index <= exact_completion_index
        ):
            errors.append("contrast_skipped must follow completed exact confirmation")

    confirmation_terminal_index = None
    if contrast_start_index is not None:
        terminal_indices = [
            index for index in (contrast_completion_index, contrast_unavailable_index)
            if index is not None
        ]
        if len(terminal_indices) > 1:
            errors.append("contrast confirmation has multiple terminal events")
        elif len(terminal_indices) == 1:
            confirmation_terminal_index = terminal_indices[0]
        elif run_closed:
            errors.append("closed search has no terminal contrast-confirmation event")
    elif contrast_skipped_events:
        confirmation_terminal_index = contrast_skipped_events[0][0]

    for index, event in enumerate(records):
        if event.get("event") != "candidate_final_outcome":
            continue
        if confirmation_terminal_index is None:
            errors.append(f"candidate_final_outcome at event[{index}] has no terminal confirmation event")
        elif index <= confirmation_terminal_index:
            errors.append(f"candidate_final_outcome at event[{index}] precedes terminal confirmation")

    complete = (
        not errors and run_closed and pool_finalized and replayable
        and not unresolved_receipts and not missing_outcomes and not unresolved_outcomes
        and not stages_unresolved
        and not (exact_starts and not exact_completions and run_closed)
        and not (batches and not contrast_completions and run_closed)
        and not (contrast_starts and not contrast_completions and not contrast_unavailable and run_closed)
    )
    valid = not errors
    status = "INVALID" if not valid else ("VALID_COMPLETE" if complete else "VALID_INCOMPLETE")
    return {
        "status": status, "valid": valid, "complete": complete,
        "replayable": bool(valid and complete and replayable),
        "event_count": len(records), "chain_verified": chain_verified,
        "run_id": next(iter(run_ids)) if len(run_ids) == 1 else None,
        "dataset_id": dataset_id if isinstance(dataset_id, str) else None,
        "split_id": split_id if isinstance(split_id, str) else None,
        "dataset_version": dataset_version if isinstance(dataset_version, str) else None,
        "source_revision": source_revision if isinstance(source_revision, str) else None,
        "candidate_receipts_received": len(receipts),
        "candidate_receipts_with_terminal_event": len(receipts) - len(unresolved_receipts),
        "candidate_proposals_received": sum(candidate_identity[0] != "first_pass" for candidate_identity in receipts),
        "candidate_proposals_with_terminal_event": sum(
            candidate_identity[0] != "first_pass"
            and bool(candidate_terminal_events_by_identity.get(candidate_identity))
            for candidate_identity in receipts
        ),
        "first_pass_candidate_received": ("first_pass", "first_pass") in receipts,
        "first_pass_candidate_terminal": bool(candidate_terminal_events_by_identity.get(("first_pass", "first_pass"))),
        "candidate_pool_size": len(reconstructed_pool),
        "candidate_outcomes_recorded": sum(len(labels) == 1 for labels in outcomes.values()),
        "candidate_outcomes_missing": missing_outcomes,
        "candidate_outcomes_unresolved": unresolved_outcomes,
        "reconstructed_pool": reconstructed_pool,
        "candidate_lifecycle": lifecycle,
        "stage_lifecycle": stage_lifecycle,
        "stages_unresolved": stages_unresolved,
        "proposer_failures": proposer_failures,
        "confirmation_stage_failures": [
            {
                "stage": event.get("stage"),
                "error_type": event.get("error_type"),
                "sequence": event.get("sequence"),
            }
            for _index, event in confirmation_stage_failures
        ],
        "confirmation_designs": confirmation_designs,
        "measurement_reads_by_phase": measurement_reads_by_phase,
        "measurement_row_reads_total": measurement_row_reads_total,
        "unique_measurement_row_indices": unique_measurement_rows,
        "unique_measurement_row_count": len(unique_measurement_rows),
        "errors": errors, "warnings": warnings,
    }
