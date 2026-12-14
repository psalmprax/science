"""Experimental resource-bounded inspection of immutable offline snapshots.

This is not an OS security sandbox, a live database reader, or an authority.
Only fixed repository code is executed; callers supply bytes, never commands
or file paths. A successful inventory is unauthenticated development evidence.
"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

MAX_RECEIPT_BYTES = 16_384
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
MAX_INVENTORY_ROWS = 512
MAX_ADDRESS_SPACE = 128 * 1024 * 1024
WALL_SECONDS = 3.0
_STATUSES = frozenset({"CURRENT_SCHEMA_VALID", "HASH_MATCH_SCHEMA_REJECTED", "CORRUPT_OR_UNREADABLE"})


class IsolatedValidationError(ValueError):
    """Inspection was rejected, interrupted, unsupported, or incomplete."""


def _limit(kind: str) -> int:
    if kind == "receipt":
        return MAX_RECEIPT_BYTES
    if kind == "inventory":
        return MAX_SNAPSHOT_BYTES
    raise IsolatedValidationError("unsupported inspection")


def _check_input(kind: str, data: bytes) -> None:
    if type(data) is not bytes or not 0 < len(data) <= _limit(kind):
        raise IsolatedValidationError("invalid or oversized immutable input")
    if kind == "inventory" and (not data.startswith(b"SQLite format 3\x00") or data[18:20] != b"\x01\x01"):
        raise IsolatedValidationError("requires an offline rollback-journal SQLite snapshot")


def _unique_response(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    response: dict[str, Any] = {}
    for key, value in pairs:
        if key in response:
            raise IsolatedValidationError("duplicate worker response key")
        response[key] = value
    return response


def _execute(kind: str, data: bytes) -> dict[str, Any]:
    _check_input(kind, data)
    if sys.platform != "linux" or not Path(sys.executable).is_absolute():
        raise IsolatedValidationError("Linux resource limits and an absolute interpreter are required")
    try:
        with (
            tempfile.TemporaryDirectory(prefix="apedp-memory-inspection-") as folder,
            tempfile.TemporaryFile(dir=folder) as stdout,
            tempfile.TemporaryFile(dir=folder) as stderr,
        ):
            # Fixed trusted interpreter and worker; only data enters stdin.
            # File-backed output avoids accumulating arbitrary pipe output in RAM.
            result = subprocess.run(  # noqa: S603 - fixed executable, script and validated mode; no shell or user command
                [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), kind],
                input=data, stdout=stdout, stderr=stderr, timeout=WALL_SECONDS, check=False,
                cwd=folder, env={"LANG": "C"},
            )
            stdout.seek(0)
            stderr.seek(0)
            raw_output = stdout.read(4097)
            has_error = bool(stderr.read(1))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise IsolatedValidationError("inspection could not complete within resource policy") from exc
    if result.returncode != 0 or len(raw_output) > 4096 or has_error:
        raise IsolatedValidationError("inspection worker failed or returned invalid output")
    try:
        output = json.loads(raw_output, object_pairs_hook=_unique_response)
    except (ValueError, RecursionError) as exc:
        raise IsolatedValidationError("invalid inspection response") from exc
    if type(output) is not dict:
        raise IsolatedValidationError("invalid inspection response")
    return dict(output)


def validate_receipt_bytes(data: bytes) -> None:
    """Return only for a valid current receipt; otherwise raise. No provenance claim."""
    response = _execute("receipt", data)
    if set(response) != {"valid"} or response["valid"] is not True:
        raise IsolatedValidationError("receipt validation rejected")


def inventory_snapshot(data: bytes) -> dict[str, int]:
    """Return complete unauthenticated row-status counts, or raise without partial counts.

    Callers must acquire a consistent offline snapshot; bytes alone cannot
    establish that a database was copied without an outstanding journal.
    WAL-mode headers are conservatively rejected even after checkpointing.
    """
    response = _execute("inventory", data)
    counts = response.get("counts")
    if (set(response) != {"counts"} or type(counts) is not dict
            or any(key not in _STATUSES or type(value) is not int or value <= 0
                   for key, value in counts.items()) or sum(counts.values()) > MAX_INVENTORY_ROWS):
        raise IsolatedValidationError("invalid inventory response")
    return dict(counts)


def _worker(kind: str) -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (MAX_ADDRESS_SPACE, MAX_ADDRESS_SPACE))
    resource.setrlimit(resource.RLIMIT_CPU, (1, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_SNAPSHOT_BYTES, MAX_SNAPSHOT_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    data = sys.stdin.buffer.read(_limit(kind) + 1)
    _check_input(kind, data)
    # -I -S deliberately avoids site startup and importing a caller's package.
    # Load only the fixed sibling implementation from the trusted installation.
    spec = importlib.util.spec_from_file_location(
        "_apedp_isolated_memory", Path(__file__).resolve().with_name("counterfactual_memory.py"),
    )
    if spec is None or spec.loader is None:
        raise IsolatedValidationError("memory implementation unavailable")
    memory = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = memory
    spec.loader.exec_module(memory)
    if kind == "receipt":
        record = memory._decode_record(data.decode("utf-8"))
        if not memory.verify_receipt(record):
            raise IsolatedValidationError("receipt validation rejected")
        response: dict[str, Any] = {"valid": True}
    else:
        path = Path("snapshot.sqlite")
        with path.open("xb") as stream:
            stream.write(data)
        counts: dict[str, int] = {}
        with closing(memory.inspect_legacy_receipts(path)) as rows:
            for index, row in enumerate(rows, 1):
                if index > MAX_INVENTORY_ROWS:
                    raise IsolatedValidationError("inventory row limit; incomplete")
                status = row["status"]
                if status not in _STATUSES or row["promotion"] is not None or row["provenance_verified"] is not False:
                    raise IsolatedValidationError("unexpected inventory evidence")
                counts[status] = counts.get(status, 0) + 1
        response = {"counts": counts}
    print(json.dumps(response, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2 or sys.platform != "linux":
            raise IsolatedValidationError("unsupported worker invocation")
        _worker(sys.argv[1])
    except (ValueError, OSError, sqlite3.DatabaseError, RecursionError, OverflowError, MemoryError):
        # Never publish partial results or untrusted diagnostic content.
        sys.exit(1)
