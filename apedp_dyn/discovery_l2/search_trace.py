"""Opt-in, observation-safe trace records for scientific search diagnostics.

A SearchTrace stores candidate-lifecycle metadata, never raw input rows, target
values, measurements or prediction vectors. The discovery path decides what
metadata is emitted; the recorder enforces a second boundary against accidental
raw-observation fields.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_FORBIDDEN_KEYS = {
    "x",
    "y",
    "dev_x",
    "dev_y",
    "pool_x",
    "target_values",
    "targets",
    "measurements",
    "predictions",
    "prediction_values",
    "observations",
    "raw_rows",
}


def _reject_raw_observations(value: Any, path: str = "fields") -> None:
    """Reject common raw-observation payload keys at any nesting depth."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = str(key).lower()
            if name in _FORBIDDEN_KEYS:
                raise ValueError(f"search trace cannot record raw observation field: {path}.{key}")
            _reject_raw_observations(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_raw_observations(child, f"{path}[{index}]")


def _json_safe(value: Any, path: str = "fields") -> Any:
    """Normalize scalar metadata for JSON without serializing observation arrays."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child, f"{path}.{key}") for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child, f"{path}[{index}]") for index, child in enumerate(value)]
    if isinstance(value, Path):
        return str(value)
    # Support scalar types such as numpy.float64 without accepting whole arrays.
    item = getattr(value, "item", None)
    if callable(item):
        scalar = item()
        if scalar is not value:
            return _json_safe(scalar, path)
    raise ValueError(f"search trace metadata is not a supported scalar/container: {path}")


class SearchTrace:
    """Append-only, sequence-numbered trace with optional JSONL persistence.

    Tracing is opt-in. The recorder has no access to the data arrays or
    measurement callback. The caller supplies only bounded metadata for each
    event. Event ordering is deterministic for a deterministic execution;
    measured durations are diagnostic and naturally vary between runs.
    Non-finite diagnostic scalars are represented as JSON null.
    """

    schema_version = 1

    def __init__(self, path: str | Path | None = None, *, run_id: str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.run_id = str(run_id) if run_id is not None else None
        self._sequence = 0
        self._events: list[dict[str, Any]] = []

    @property
    def events(self) -> list[dict[str, Any]]:
        """Return a shallow copy of the recorded event sequence."""
        return [dict(event) for event in self._events]

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Record one JSON-compatible event without raw observations."""
        if not isinstance(event, str) or not event.strip():
            raise ValueError("trace event name must be a non-empty string")
        _reject_raw_observations(fields)
        safe_fields = _json_safe(fields)
        record: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "sequence": self._sequence,
            "event": event,
            **safe_fields,
        }
        try:
            line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"search trace event is not JSON-safe: {type(exc).__name__}") from exc
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\\n")
        self._events.append(record)
        self._sequence += 1
        return dict(record)
