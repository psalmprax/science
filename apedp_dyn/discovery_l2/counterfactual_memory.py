"""Experimental development-only diagnostic receipts; not a referee ledger."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

MAX_RECORD_BYTES = 16384
MAX_RECORD_DEPTH = 24
MAX_RECORD_NODES = 4096


def _check_structure(value: Any) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    visited = 0
    characters = 0
    while stack:
        item, depth = stack.pop()
        visited += 1
        if depth > MAX_RECORD_DEPTH or visited > MAX_RECORD_NODES:
            raise ValueError("excessive record structure")
        if type(item) is str:
            characters += len(item)
            if characters > MAX_RECORD_BYTES:
                raise ValueError("oversized record")
        elif type(item) is dict:
            if 2 * len(item) + len(stack) + visited > MAX_RECORD_NODES:
                raise ValueError("excessive record structure")
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("invalid record key")
                stack.extend(((key, depth + 1), (child, depth + 1)))
        elif type(item) in (list, tuple):
            if len(item) + len(stack) + visited > MAX_RECORD_NODES:
                raise ValueError("excessive record structure")
            stack.extend((child, depth + 1) for child in item)
        elif type(item) is int:
            if item.bit_length() > 1024:
                raise ValueError("oversized record integer")
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError("nonfinite record number")
        elif item is not None and type(item) is not bool:
            raise ValueError("invalid record value")


def _canonical(value: Any) -> bytes:
    _check_structure(value)
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")
    except RecursionError as exc:
        raise ValueError("excessive record nesting") from exc
    if len(encoded) > MAX_RECORD_BYTES:
        raise ValueError("oversized record")
    return encoded


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate stored JSON key")
        result[key] = value
    return result


def _decode_record(body: str) -> dict[str, Any]:
    if not isinstance(body, str) or len(body) > MAX_RECORD_BYTES:
        raise ValueError("oversized or invalid stored record")
    if len(body.encode("utf-8")) > MAX_RECORD_BYTES:
        raise ValueError("oversized stored record")
    try:
        result = json.loads(body, object_pairs_hook=_unique_json_object)
    except RecursionError as exc:
        raise ValueError("excessive stored record nesting") from exc
    if not isinstance(result, dict):
        raise ValueError("invalid stored record")
    _check_structure(result)
    return result


def _validate_report(report: dict[str, Any]) -> None:
    def require(ok: bool) -> None:
        if not ok:
            raise ValueError("invalid development diagnostic schema")

    def number(v: Any) -> bool:
        try:
            return type(v) in (int, float) and 0 <= v <= float("inf") and math.isfinite(v)
        except OverflowError:
            return False

    def integer(v: Any, low: int, high: int) -> bool:
        return type(v) is int and low <= v <= high

    def measurement(m: Any, width: int, fields: set[str]) -> None:
        require(isinstance(m, dict))
        if m.get("status") == "UNRESOLVED":
            require(set(m) == {"status"})
            return
        require(set(m) == fields | {"status", "rank"} and m.get("status") == "MEASURED")
        require(integer(m["rank"], 0, width))
        for field in fields:
            v = m[field]
            require((field == "condition" and v is None) or number(v))
            if field == "condition" and v is not None:
                require(v >= 1)

    require(isinstance(report, dict))
    schema = report.get("schema")
    if schema == "apedp.conditioning-diagnostic/v1":
        require(set(report) == {"schema", "scope", "rows", "columns", "baseline",
                                "alternative", "causal_claim", "promotion"})
        require(report["scope"] == "DEVELOPMENT_IN_SAMPLE")
        require(report["causal_claim"] is None and report["promotion"] is None)
        require(integer(report["columns"], 1, 64))
        require(integer(report["rows"], report["columns"], 4096))
        for field in ("baseline", "alternative"):
            measurement(report[field], report["columns"], {"residual_rms", "condition"})
    elif schema == "apedp.representation-diagnostic/v1":
        require(set(report) == {"schema", "scope", "train_rows", "validation_rows",
                                "basis_width", "results", "partition_check",
                                "near_duplicate_atol", "group_disjoint_checked",
                                "temporal_disjoint_checked", "temporal_gap",
                                "independence_verified", "selected", "promotion"})
        require(report["scope"] == "CALLER_SUPPLIED_DEVELOPMENT_PARTITIONS")
        require(report["selected"] is None and report["promotion"] is None)
        require(report["independence_verified"] is False)
        require(report["partition_check"] == "EXACT_INPUT_DISJOINT")
        require(integer(report["basis_width"], 4, 4))
        require(integer(report["train_rows"], 4, 4096))
        require(integer(report["validation_rows"], 4, 4096))
        require(number(report["near_duplicate_atol"]) and number(report["temporal_gap"]))
        require(type(report["group_disjoint_checked"]) is bool)
        require(type(report["temporal_disjoint_checked"]) is bool)
        require(report["temporal_disjoint_checked"] or report["temporal_gap"] == 0)
        results = report["results"]
        require(isinstance(results, dict))
        require(set(results) == {"ADDITIVE_SQUARE", "PRODUCT", "SUM_SQUARE"})
        for result in results.values():
            measurement(result, 4, {"train_rms", "validation_rms"})
    else:
        raise ValueError("unsupported development diagnostic schema")


def make_receipt(*, dataset_digest: str, revision: str,
                 report: dict[str, Any], cpu_seconds: float) -> dict[str, Any]:
    """Bind caller-supplied provenance to a diagnostic result, not a verdict."""
    if type(dataset_digest) is not str or len(dataset_digest) != 64 or not re.fullmatch(r"[0-9a-f]{64}", dataset_digest):
        raise ValueError("expected SHA-256 dataset digest")
    if type(revision) is not str or len(revision) != 40 or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected Git revision")
    if type(cpu_seconds) not in (int, float):
        raise ValueError("expected finite nonnegative CPU seconds")
    _check_structure(cpu_seconds)
    try:
        seconds = float(cpu_seconds)
    except OverflowError as exc:
        raise ValueError("expected finite nonnegative CPU seconds") from exc
    if not 0 <= seconds < float("inf"):
        raise ValueError("expected finite nonnegative CPU seconds")
    _check_structure(report)
    _validate_report(report)
    payload = {
        "schema": "apedp.counterfactual-receipt/v1",
        "dataset_digest": dataset_digest,
        "revision": revision,
        "cpu_seconds": seconds,
        "provenance_verified": False,
        "report": json.loads(_canonical(report)),
    }
    return {"payload": payload, "digest": hashlib.sha256(_canonical(payload)).hexdigest()}


def verify_receipt(receipt: dict[str, Any]) -> bool:
    """Check integrity and schema, not authenticity or independent evidence."""
    try:
        p = receipt["payload"]
        rebuilt = make_receipt(dataset_digest=p["dataset_digest"],
                               revision=p["revision"], report=p["report"],
                               cpu_seconds=p["cpu_seconds"])
        return _canonical(receipt) == _canonical(rebuilt)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return False


class QuarantineInventoryError(ValueError):
    """The database schema is unsupported or the inventory could not complete."""


_RECEIPT_SCAN = (
    "SELECT CASE WHEN typeof(digest)='text' AND length(CAST(digest AS BLOB))=64 THEN digest END, "
    "CASE WHEN typeof(body)='text' AND length(CAST(body AS BLOB))<=16384 THEN body END "
    "FROM receipts ORDER BY rowid"
)
_QUARANTINE_SCAN = (
    "SELECT rowid, CASE WHEN typeof(digest)='text' AND length(CAST(digest AS BLOB))=64 THEN digest END, "
    "CASE WHEN typeof(body)='text' AND length(CAST(body AS BLOB))<=16384 THEN body END "
    "FROM receipts ORDER BY rowid"
)


def inspect_legacy_receipts(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read-only inventory of known schema variants, never authenticated evidence.

    Invalid chain metadata does not prevent forensic row inventory. An invalid
    schema or database-level read error aborts the inventory; partial results
    are not a complete inventory. Unknown schemas are not queried as receipts.
    """
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        try:
            db.execute("BEGIN")
            version = db.execute("PRAGMA main.user_version").fetchone()[0]
            if version not in (0, 1, 2) or _memory_schema(db) != _expected_memory_schema(version):
                raise QuarantineInventoryError("unsupported quarantine database schema")
            for rowid, digest, body in db.execute(
                _QUARANTINE_SCAN
            ):
                status = "CORRUPT_OR_UNREADABLE"
                try:
                    record = _decode_record(body)
                    payload = record["payload"]
                    if (set(record) == {"payload", "digest"}
                            and isinstance(payload, dict)
                            and record["digest"] == digest
                            and hashlib.sha256(_canonical(payload)).hexdigest() == digest):
                        status = ("CURRENT_SCHEMA_VALID" if verify_receipt(record)
                                  else "HASH_MATCH_SCHEMA_REJECTED")
                except (KeyError, TypeError, ValueError, OverflowError):
                    pass
                yield {"rowid": rowid, "status": status, "promotion": None,
                       "provenance_verified": False}
        except sqlite3.DatabaseError as exc:
            raise QuarantineInventoryError("quarantine database unreadable; inventory incomplete") from exc


_RECEIPTS_DDL = "CREATE TABLE receipts (digest TEXT PRIMARY KEY, body TEXT NOT NULL)"
_CHAIN_DDL = ("CREATE TABLE chain_state "
              "(id INTEGER PRIMARY KEY CHECK(id=1), count INTEGER NOT NULL, head TEXT NOT NULL)")
_ANCHORS_DDL = "CREATE TABLE anchors (ledger_id TEXT PRIMARY KEY, body TEXT NOT NULL)"
_MIGRATION_DDL = ("CREATE TABLE migration_marker "
                  "(id INTEGER PRIMARY KEY CHECK(id=1), operation_id TEXT NOT NULL, "
                  "permit_digest TEXT NOT NULL)")


def _ddl_tokens(sql: str | None) -> tuple[str, ...] | None:
    if sql is None:
        return None
    # The supported DDL is ASCII and contains no quoted literals. Preserve
    # token boundaries; never equate e.g. bodyTEXT with body TEXT.
    if not sql.isascii():
        return (sql,)
    return tuple(re.findall(r"[a-z_][a-z_0-9]*|[0-9]+|[^\s]", sql.lower()))


def _memory_schema(db: sqlite3.Connection) -> tuple[tuple[str, str, str, tuple[str, ...] | None], ...]:
    return tuple(
        (kind, name, table, _ddl_tokens(sql))
        for kind, name, table, sql in db.execute(
            "SELECT type, CASE WHEN length(CAST(name AS BLOB))<=256 THEN name ELSE '' END, "
            "CASE WHEN length(CAST(tbl_name AS BLOB))<=256 THEN tbl_name ELSE '' END, "
            "CASE WHEN sql IS NULL THEN NULL WHEN length(CAST(sql AS BLOB))<=16384 "
            "THEN sql ELSE '' END FROM main.sqlite_master ORDER BY type, name LIMIT 5"
        )
    )


@lru_cache(maxsize=3)
def _expected_memory_schema(version: int) -> tuple[tuple[str, str, str, tuple[str, ...] | None], ...]:
    # Ask the same SQLite runtime to generate its implicit primary-key index.
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(_RECEIPTS_DDL)
        if version in (1, 2):
            db.execute(_CHAIN_DDL)
        if version == 2:
            db.execute(_MIGRATION_DDL)
        return _memory_schema(db)


def _validate_memory_schema(db: sqlite3.Connection, version: int, *, allow_empty: bool = False) -> None:
    """Check the allowlisted schema within the caller's current transaction.

    This is local structural integrity, not external authentication. Other
    historical DDL variants must be reviewed before they can be migrated.
    """
    if version not in (0, 1, 2) or db.execute("PRAGMA main.user_version").fetchone()[0] != version:
        raise ValueError("unexpected memory schema version")
    actual = _memory_schema(db)
    if version == 0 and allow_empty and not actual:
        return
    if actual != _expected_memory_schema(version):
        raise ValueError("unexpected memory schema")
    if version in (1, 2):
        rows = db.execute(
            "SELECT id, CASE WHEN typeof(count)='integer' THEN count END, "
            "CASE WHEN length(CAST(head AS BLOB))=64 THEN head END FROM main.chain_state LIMIT 2"
        ).fetchall()
        if not rows:
            raise ValueError("missing initialized chain state")
        if len(rows) != 1:
            raise ValueError("invalid chain state cardinality")
        ident, count, head = rows[0]
        if (type(ident) is not int or ident != 1 or type(count) is not int or count < 0
                or type(head) is not str or re.fullmatch(r"[0-9a-f]{64}", head) is None):
            raise ValueError("invalid chain state")
    if version == 2:
        _read_migration_marker(db)


def _read_migration_marker(db: sqlite3.Connection) -> tuple[str, str]:
    rows = db.execute(
        "SELECT id, CASE WHEN length(CAST(operation_id AS BLOB)) <= 32 THEN operation_id END, "
        "CASE WHEN length(CAST(permit_digest AS BLOB)) <= 64 THEN permit_digest END "
        "FROM main.migration_marker LIMIT 2"
    ).fetchall()
    if len(rows) != 1:
        raise ValueError("invalid migration marker cardinality")
    ident, operation, digest = rows[0]
    if (type(ident) is not int or ident != 1 or type(operation) is not str
            or re.fullmatch(r"[0-9a-f]{32}", operation) is None or type(digest) is not str
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        raise ValueError("invalid migration marker")
    return operation, digest


@lru_cache(maxsize=1)
def _expected_anchor_schema() -> tuple[tuple[str, str, str, tuple[str, ...] | None], ...]:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(_ANCHORS_DDL)
        return _memory_schema(db)


def _validate_anchor_schema(db: sqlite3.Connection, *, allow_empty: bool = False) -> None:
    if db.execute("PRAGMA main.user_version").fetchone()[0] != 0:
        raise ValueError("unexpected anchor schema version")
    actual = _memory_schema(db)
    if allow_empty and not actual:
        return
    if actual != _expected_anchor_schema():
        raise ValueError("unexpected anchor schema")


def _open_existing(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Existing-store access must never create a replacement database."""
    mode = "ro" if read_only else "rw"
    return sqlite3.connect(path.resolve().as_uri() + f"?mode={mode}", uri=True)


class CounterfactualMemory:
    """Transactional receipt storage; integrity is not authentication."""

    def __init__(self, path: str | Path, *,
                 legacy_authority: MonotonicAuthority | None = None,
                 legacy_keyring: AnchorKeyring | None = None,
                 ledger_id: str | None = None,
                 migration: MigrationAuthorization | None = None) -> None:
        self.path = Path(path)
        self._migration_marker: tuple[str, str] | None = None
        self._migration_checkpoint: dict[str, Any] | None = None
        legacy_args = legacy_authority is not None or legacy_keyring is not None or ledger_id is not None
        if migration is not None:
            if legacy_args:
                raise ValueError("conflicting migration authorization")
            self.path = self.path.resolve(strict=True)
            permit, payload, marker = _migration_snapshot(migration)
            identity = _destination_identity(self.path)
            _validate_confirmed_destination(self.path, identity, marker, payload["checkpoint"])
            # An independently authenticated authority must inspect durable
            # destination evidence; a local marker is never authorization.
            if migration.authority.confirm_migration(
                json.loads(_canonical(permit)), destination_id=migration.destination_id,
                path=self.path,
            ) is not True:
                raise ValueError("migration confirmation unavailable or rejected")
            # Recheck after the external call, without holding a destination lock
            # across confirmation. A successful ACK alone is not local integrity.
            _validate_confirmed_destination(self.path, identity, marker, payload["checkpoint"])
            self._migration_marker = marker
            self._migration_checkpoint = payload["checkpoint"]
            return

        connection = _open_existing(self.path) if legacy_args else sqlite3.connect(self.path)
        with closing(connection) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 2:
                raise ValueError("migrated memory requires authority confirmation")
            if version not in (0, 1):
                raise ValueError("unsupported memory schema version")
            tables = {name for kind, name, _, _ in _memory_schema(db) if kind == "table"}
            if version == 0 and "chain_state" in tables:
                raise ValueError("legacy version conflicts with initialized chain state")
            if version == 1 and not {"receipts", "chain_state"} <= tables:
                raise ValueError("missing initialized memory table")
            legacy = version == 0 and "receipts" in tables
            _validate_memory_schema(db, version, allow_empty=version == 0 and not legacy)
            if legacy:
                raise ValueError("legacy migration requires authenticated authority and single-use permit")
            if legacy_args:
                raise ValueError("migration authorization supplied for nonlegacy database")
            if version == 1:
                return
            db.execute(_RECEIPTS_DDL)
            db.execute(_CHAIN_DDL)
            db.execute("INSERT INTO chain_state VALUES (1, ?, ?)", (0, "0" * 64))
            db.execute("PRAGMA user_version=1")
            _validate_memory_schema(db, 1)

    def _required_migration_checkpoint(self, db: sqlite3.Connection) -> dict[str, Any] | None:
        """Validate operational schema and marker; caller must audit returned prefix."""
        if self._migration_marker is None:
            _validate_memory_schema(db, 1)
            return None
        _validate_memory_schema(db, 2)
        if _read_migration_marker(db) != self._migration_marker:
            raise ValueError("migration marker changed")
        if self._migration_checkpoint is None:
            raise ValueError("migration history does not extend permit checkpoint")
        return self._migration_checkpoint

    def _validate_operational(self, db: sqlite3.Connection) -> tuple[int, str] | None:
        """Validate schema and, for v2, return the audited state of this transaction."""
        required = self._required_migration_checkpoint(db)
        if required is None:
            return None
        state = _audit_prefix_transaction(db, required)
        if state is None:
            raise ValueError("migration history does not extend permit checkpoint")
        return state

    @staticmethod
    def _audit_transaction(db: sqlite3.Connection) -> tuple[int, str]:
        count, head = 0, "0" * 64
        for digest, body in db.execute(_RECEIPT_SCAN):
            record = _decode_record(body)
            if not verify_receipt(record) or record["digest"] != digest:
                raise ValueError("invalid stored receipt")
            count += 1
            head = _chain_step(head, count, digest)
        if db.execute("SELECT count, head FROM chain_state WHERE id=1").fetchone() != (count, head):
            raise ValueError("chain state disagrees with receipt history")
        return count, head

    def append(self, receipt: dict[str, Any]) -> bool:
        """Insert once; return False for an identical existing receipt."""
        return self.append_batch([receipt]) == 1

    def append_batch(self, receipts: list[dict[str, Any]]) -> int:
        """Audit once and atomically append up to 256 receipts in input order."""
        if not isinstance(receipts, list) or not 1 <= len(receipts) <= 256:
            raise ValueError("expected 1 to 256 receipts")
        records = []
        for receipt in receipts:
            if not verify_receipt(receipt):
                raise ValueError("invalid receipt")
            records.append((receipt["digest"], _canonical(receipt).decode("utf-8")))
        inserted = 0
        with closing(_open_existing(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            audited = self._validate_operational(db)
            # The v2 prefix check already audited the full receipt history in
            # this same write transaction. Never reuse state across transactions.
            count, head = audited if audited is not None else self._audit_transaction(db)
            for digest, body in records:
                row = db.execute("SELECT body FROM receipts WHERE digest = ?", (digest,)).fetchone()
                if row is not None:
                    if row[0] != body:
                        raise ValueError("stored receipt mismatch")
                    continue
                if db.execute("INSERT INTO receipts VALUES (?, ?)", (digest, body)).rowcount != 1:
                    raise ValueError("receipt insertion did not affect exactly one row")
                count += 1
                inserted += 1
                head = _chain_step(head, count, digest)
            if inserted:
                if db.execute(
                    "UPDATE chain_state SET count=?, head=? WHERE id=1", (count, head),
                ).rowcount != 1:
                    raise ValueError("chain update did not affect exactly one row")
        return inserted

    def stored_checkpoint(self) -> dict[str, Any]:
        """Read the transactional head; this is not an independent audit."""
        with closing(_open_existing(self.path, read_only=True)) as db, db:
            db.execute("BEGIN")
            self._validate_operational(db)
            count, head = db.execute("SELECT count, head FROM chain_state WHERE id=1").fetchone()
        return {"schema": "apedp.counterfactual-checkpoint/v1", "count": count, "head": head}

    def iter_receipts(self) -> Iterator[dict[str, Any]]:
        """Stream a consistent read transaction; reject corrupt records."""
        with closing(_open_existing(self.path, read_only=True)) as db, db:
            db.execute("BEGIN")
            self._validate_operational(db)
            for digest, body in db.execute(
                _RECEIPT_SCAN
            ):
                receipt = _decode_record(body)
                if not verify_receipt(receipt) or receipt["digest"] != digest:
                    raise ValueError("stored receipt failed integrity check")
                yield receipt

    def replay(self) -> list[dict[str, Any]]:
        return list(self.iter_receipts())

    def checkpoint(self) -> dict[str, Any]:
        """Compute ordered checkpoint without loading all receipt bodies."""
        head = "0" * 64
        count = 0
        for count, receipt in enumerate(self.iter_receipts(), 1):
            head = _chain_step(head, count, receipt["digest"])
        return {"schema": "apedp.counterfactual-checkpoint/v1",
                "count": count, "head": head}

    def verify_prefix(self, checkpoint: dict[str, Any]) -> bool:
        """Verify an external prefix and reconcile the entire local snapshot.

        A valid prefix does not authenticate later receipts; it does require
        the suffix and the stored chain state to be internally consistent.
        """
        try:
            with closing(_open_existing(self.path, read_only=True)) as db, db:
                db.execute("BEGIN")
                required = self._required_migration_checkpoint(db)
                checkpoints = (checkpoint,) if required is None else (required, checkpoint)
                return _audit_prefixes_transaction(db, checkpoints) is not None
        except (ValueError, TypeError, sqlite3.DatabaseError, OverflowError):
            return False


def _verify_prefix_transaction(db: sqlite3.Connection, checkpoint: dict[str, Any]) -> bool:
    return _audit_prefix_transaction(db, checkpoint) is not None


def _audit_prefix_transaction(db: sqlite3.Connection, checkpoint: dict[str, Any]) -> tuple[int, str] | None:
    return _audit_prefixes_transaction(db, (checkpoint,))


def _audit_prefixes_transaction(
    db: sqlite3.Connection, checkpoints: tuple[dict[str, Any], ...],
) -> tuple[int, str] | None:
    """Check every required prefix and the complete history in one snapshot scan."""
    required: dict[int, str] = {}
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, dict) or set(checkpoint) != {"schema", "count", "head"}:
            return None
        count, digest = checkpoint["count"], checkpoint["head"]
        if (checkpoint["schema"] != "apedp.counterfactual-checkpoint/v1"
                or type(count) is not int or count < 0 or type(digest) is not str
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
            return None
        if count in required and required[count] != digest:
            return None
        required[count] = digest
    head = "0" * 64
    index = 0
    if required.get(0, head) != head:
        return None
    for digest, body in db.execute(_RECEIPT_SCAN):
        record = _decode_record(body)
        if not verify_receipt(record) or record["digest"] != digest:
            return None
        index += 1
        head = _chain_step(head, index, digest)
        if required.get(index, head) != head:
            return None
    state = db.execute("SELECT count, head FROM chain_state WHERE id=1").fetchone()
    return (index, head) if all(count <= index for count in required) and state == (index, head) else None


def _chain_step(head: str, index: int, digest: str) -> str:
    return hashlib.sha256(_canonical({
        "sequence": index, "previous": head, "receipt": digest,
    })).hexdigest()


def history_checkpoint(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Commit to ordered receipt history; retain checkpoint outside the store."""
    head = "0" * 64
    seen = set()
    for index, receipt in enumerate(receipts, 1):
        if not verify_receipt(receipt) or receipt["digest"] in seen:
            raise ValueError("invalid or duplicate history receipt")
        seen.add(receipt["digest"])
        head = _chain_step(head, index, receipt["digest"])
    return {"schema": "apedp.counterfactual-checkpoint/v1",
            "count": len(receipts), "head": head}


def verify_history(receipts: list[dict[str, Any]], checkpoint: dict[str, Any]) -> bool:
    """Compare with a previously trusted checkpoint, not a self-issued proof."""
    try:
        return _canonical(history_checkpoint(receipts)) == _canonical(checkpoint)
    except (TypeError, ValueError, OverflowError):
        return False


def authenticate_checkpoint(checkpoint: dict[str, Any], *, ledger_id: str,
                            key: bytes) -> dict[str, Any]:
    """Authenticate an externally retained checkpoint with a caller-managed key."""
    if not isinstance(key, bytes) or len(key) < 32 or not ledger_id:
        raise ValueError("expected ledger identity and at least 32 key bytes")
    if (set(checkpoint) != {"schema", "count", "head"}
            or checkpoint["schema"] != "apedp.counterfactual-checkpoint/v1"
            or type(checkpoint["count"]) is not int or checkpoint["count"] < 0
            or not isinstance(checkpoint["head"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", checkpoint["head"])):
        raise ValueError("invalid checkpoint")
    payload = {"schema": "apedp.authenticated-checkpoint/v1",
               "ledger_id": ledger_id, "checkpoint": dict(checkpoint)}
    return {"payload": payload, "mac": hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()}


def verify_authenticated_prefix(store: CounterfactualMemory, anchor: dict[str, Any],
                                *, ledger_id: str, key: bytes) -> bool:
    """Verify MAC and history against an independently supplied anchor."""
    try:
        checkpoint = anchor["payload"]["checkpoint"]
        expected = authenticate_checkpoint(checkpoint, ledger_id=ledger_id, key=key)
        if anchor["payload"] != expected["payload"] or set(anchor) != {"payload", "mac"}:
            return False
        return hmac.compare_digest(anchor["mac"], expected["mac"]) and store.verify_prefix(checkpoint)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def advance_authenticated_anchor(
    store: CounterfactualMemory, previous: dict[str, Any], *,
    ledger_id: str, key: bytes,
) -> dict[str, Any]:
    """Advance a trusted anchor using one consistent database snapshot.

    The caller must retain the latest anchor independently and serialize
    publication. This function does not provide external durable storage.
    """
    try:
        old = previous["payload"]["checkpoint"]
        expected = authenticate_checkpoint(old, ledger_id=ledger_id, key=key)
        if previous["payload"] != expected["payload"] or set(previous) != {"payload", "mac"}:
            raise ValueError("invalid previous anchor")
        if not hmac.compare_digest(previous["mac"], expected["mac"]):
            raise ValueError("invalid previous anchor")
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("invalid previous anchor") from exc
    with closing(_open_existing(store.path, read_only=True)) as db, db:
        db.execute("BEGIN")
        required = store._required_migration_checkpoint(db)
        checkpoints = (old,) if required is None else (required, old)
        state = _audit_prefixes_transaction(db, checkpoints)
        if state is None:
            raise ValueError("history does not extend trusted anchor or required migration checkpoint, "
                             "or chain state disagrees with receipt history")
        count, head = state
    return authenticate_checkpoint(
        {"schema": "apedp.counterfactual-checkpoint/v1", "count": count, "head": head},
        ledger_id=ledger_id, key=key,
    )


class ExternalAnchorStore:
    """Separate SQLite anchor store; requires independently protected storage.

    Local SQLite cannot prevent rollback of the entire anchor store.
    """

    def __init__(self, path: str | Path, memory: CounterfactualMemory) -> None:
        self.path = Path(path)
        if self.path.resolve() == memory.path.resolve() or (
            self.path.exists() and memory.path.exists()
            and self.path.samefile(memory.path)
        ):
            raise ValueError("anchor storage must be separate from receipt storage")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            _validate_anchor_schema(db, allow_empty=True)
            db.execute("CREATE TABLE IF NOT EXISTS anchors "
                       "(ledger_id TEXT PRIMARY KEY, body TEXT NOT NULL)")
            _validate_anchor_schema(db)

    def initialize(self, *, ledger_id: str, key: bytes) -> None:
        anchor = authenticate_checkpoint(
            {"schema": "apedp.counterfactual-checkpoint/v1", "count": 0, "head": "0"*64},
            ledger_id=ledger_id, key=key,
        )
        with closing(_open_existing(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            _validate_anchor_schema(db)
            if db.execute("INSERT INTO anchors VALUES (?, ?)",
                          (ledger_id, _canonical(anchor).decode("utf-8"))).rowcount != 1:
                raise ValueError("anchor insertion did not affect exactly one row")

    def read(self, ledger_id: str) -> dict[str, Any]:
        with closing(_open_existing(self.path, read_only=True)) as db, db:
            db.execute("BEGIN")
            _validate_anchor_schema(db)
            row = db.execute(
                "SELECT CASE WHEN length(CAST(body AS BLOB)) <= 16384 THEN body ELSE NULL END "
                "FROM anchors WHERE ledger_id=?", (ledger_id,),
            ).fetchone()
        if row is None:
            raise ValueError("missing external anchor")
        return _decode_record(row[0])

    def advance(self, memory: CounterfactualMemory, expected: dict[str, Any], *,
                ledger_id: str, key: bytes) -> dict[str, Any]:
        """Compare-and-swap a verified extension; stale publishers fail closed."""
        if self.path.resolve() == memory.path.resolve() or (
            self.path.exists() and memory.path.exists() and self.path.samefile(memory.path)
        ):
            raise ValueError("anchor storage must be separate from receipt storage")
        with closing(_open_existing(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            _validate_anchor_schema(db)
            row = db.execute(
                "SELECT CASE WHEN length(CAST(body AS BLOB)) <= 16384 THEN body ELSE NULL END "
                "FROM anchors WHERE ledger_id=?", (ledger_id,),
            ).fetchone()
            if row is None or row[0] != _canonical(expected).decode("utf-8"):
                raise ValueError("missing or stale external anchor")
            updated = advance_authenticated_anchor(
                memory, expected, ledger_id=ledger_id, key=key,
            )
            if db.execute("UPDATE anchors SET body=? WHERE ledger_id=?",
                          (_canonical(updated).decode("utf-8"), ledger_id)).rowcount != 1:
                raise ValueError("anchor update did not affect exactly one row")
            return updated


class MonotonicAuthority(Protocol):
    """External trusted service; implementations must prevent state rollback."""

    def read(self, ledger_id: str) -> dict[str, Any]:
        ...

    def compare_and_swap(self, ledger_id: str, expected: dict[str, Any],
                         updated: dict[str, Any]) -> bool:
        ...


def publish_trusted_anchor(
    memory: CounterfactualMemory, authority: MonotonicAuthority, *,
    ledger_id: str, key: bytes,
) -> dict[str, Any]:
    """Publish only a verified extension of the authority's current anchor.

    Authority transport, authentication and rollback resistance are deployment
    requirements, not properties established by this protocol.
    """
    previous = json.loads(_canonical(authority.read(ledger_id)))
    updated = advance_authenticated_anchor(
        memory, previous, ledger_id=ledger_id, key=key,
    )
    if authority.compare_and_swap(
        ledger_id, json.loads(_canonical(previous)), json.loads(_canonical(updated)),
    ) is not True:
        raise ValueError("trusted authority rejected publication")
    return updated


class AnchorKeyring:
    """Caller-provisioned key policy; secrets are never persisted here."""

    def __init__(self, keys: dict[str, bytes], *, active: str,
                 revoked: frozenset[str] = frozenset()) -> None:
        if any(not isinstance(k, str) or not k or not isinstance(v, bytes)
               or len(v) < 32 for k, v in keys.items()):
            raise ValueError("invalid keyring")
        if active not in keys or active in revoked:
            raise ValueError("invalid active key")
        if len(set(keys.values())) != len(keys):
            raise ValueError("key material must not be reused across identities")
        self._keys = dict(keys)
        self._active = active
        self._revoked = frozenset(revoked)

    def sign(self, checkpoint: dict[str, Any], *, ledger_id: str) -> dict[str, Any]:
        key_id = self._active
        key = self._keys[key_id]
        inner = authenticate_checkpoint(checkpoint, ledger_id=ledger_id, key=key)
        payload = {"schema": "apedp.keyed-anchor/v1", "key_id": key_id,
                   "anchor": inner}
        return {"payload": payload,
                "mac": hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()}

    def verify(self, envelope: dict[str, Any], *, ledger_id: str) -> dict[str, Any]:
        """Return verified legacy-format anchor or reject unknown/revoked keys."""
        try:
            payload = envelope["payload"]
            key_id = payload["key_id"]
            if key_id in self._revoked:
                raise ValueError("revoked key")
            key = self._keys[key_id]
            inner = payload["anchor"]
            expected = authenticate_checkpoint(
                inner["payload"]["checkpoint"], ledger_id=ledger_id, key=key,
            )
            if (set(envelope) != {"payload", "mac"}
                    or set(payload) != {"schema", "key_id", "anchor"}
                    or payload["schema"] != "apedp.keyed-anchor/v1"
                    or inner != expected
                    or not hmac.compare_digest(envelope["mac"], hmac.new(
                        key, _canonical(payload), hashlib.sha256,
                    ).hexdigest())):
                raise ValueError("invalid keyed anchor")
            return expected
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("invalid keyed anchor") from exc

    def sign_migration_permit(self, checkpoint: dict[str, Any], *, ledger_id: str,
                              destination_id: str, operation_id: str,
                              expires_at: int) -> dict[str, Any]:
        """Authority-side signing helper; signing alone does not reserve a permit."""
        payload = {
            "schema": "apedp.migration-permit/v1", "key_id": self._active,
            "ledger_id": ledger_id, "destination_id": destination_id,
            "operation_id": operation_id, "checkpoint": checkpoint,
            "expires_at": expires_at,
        }
        key = self._keys[self._active]
        _validate_migration_payload(payload, key, ledger_id, destination_id)
        snapshot = json.loads(_canonical(payload))
        return {"payload": snapshot,
                "mac": hmac.new(key, _canonical(snapshot), hashlib.sha256).hexdigest()}

    def verify_migration_permit(self, envelope: dict[str, Any], *, ledger_id: str,
                                destination_id: str, for_reservation: bool = False) -> dict[str, Any]:
        """Verify signature and identity; the authority enforces expiry and freshness."""
        try:
            _check_structure(envelope)
            if set(envelope) != {"payload", "mac"}:
                raise ValueError("invalid migration permit envelope")
            payload = envelope["payload"]
            key_id = payload["key_id"]
            if key_id in self._revoked or (for_reservation and key_id != self._active):
                raise ValueError("revoked or inactive migration key")
            key = self._keys[key_id]
            _validate_migration_payload(payload, key, ledger_id, destination_id)
            expected = hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(envelope["mac"], expected):
                raise ValueError("invalid migration permit signature")
            verified = json.loads(_canonical(payload))
            if not isinstance(verified, dict):
                raise ValueError("invalid verified migration payload")
            return verified
        except (AttributeError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError("invalid migration permit") from exc

    def advance(self, memory: CounterfactualMemory, envelope: dict[str, Any], *,
                ledger_id: str) -> dict[str, Any]:
        inner = self.verify(envelope, ledger_id=ledger_id)
        old_key = self._keys[envelope["payload"]["key_id"]]
        updated = advance_authenticated_anchor(
            memory, inner, ledger_id=ledger_id, key=old_key,
        )
        return self.sign(updated["payload"]["checkpoint"], ledger_id=ledger_id)


def publish_keyed_anchor(
    memory: CounterfactualMemory, authority: MonotonicAuthority, *,
    ledger_id: str, keyring: AnchorKeyring,
) -> dict[str, Any]:
    """Rotate or extend an authenticated anchor through the trusted authority."""
    previous = json.loads(_canonical(authority.read(ledger_id)))
    updated = keyring.advance(memory, previous, ledger_id=ledger_id)
    if authority.compare_and_swap(
        ledger_id, json.loads(_canonical(previous)), json.loads(_canonical(updated)),
    ) is not True:
        raise ValueError("trusted authority rejected keyed publication")
    return updated



def inspect_anchor_publication(
    memory: CounterfactualMemory, authority: MonotonicAuthority, attempted: dict[str, Any], *,
    ledger_id: str, key: bytes | None = None, keyring: AnchorKeyring | None = None,
) -> str:
    """Observe an attempted publication without retrying or claiming its outcome.

    Retain the signed attempted envelope before CAS (using advance_authenticated_anchor
    or AnchorKeyring.advance). Read a trusted authority after an uncertain ACK.
    Verify both envelopes and their prefixes in a single full local snapshot.
    The result describes observed state only, not which publisher caused it,
    nor whether an earlier or unobserved operation committed. A later observation
    may differ; transport, freshness and durable authority trust are prerequisites.
    """
    if (key is None) == (keyring is None):
        raise ValueError("exactly one anchor verification policy required")

    def checked(envelope: dict[str, Any]) -> dict[str, Any]:
        if keyring is not None:
            return dict(keyring.verify(envelope, ledger_id=ledger_id)["payload"]["checkpoint"])
        if key is None:
            raise ValueError("missing anchor key")
        try:
            checkpoint = envelope["payload"]["checkpoint"]
            expected = authenticate_checkpoint(checkpoint, ledger_id=ledger_id, key=key)
            if (set(envelope) != {"payload", "mac"} or envelope["payload"] != expected["payload"]
                    or not hmac.compare_digest(envelope["mac"], expected["mac"])):
                raise ValueError("invalid observed anchor")
            return dict(checkpoint)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("invalid observed anchor") from exc

    proposed = json.loads(_canonical(attempted))
    proposal = checked(proposed)
    observed = json.loads(_canonical(authority.read(ledger_id)))
    current = checked(observed)
    with closing(_open_existing(memory.path, read_only=True)) as db, db:
        db.execute("BEGIN")
        required = memory._required_migration_checkpoint(db)
        checkpoints = (proposal, current) if required is None else (required, proposal, current)
        if _audit_prefixes_transaction(db, checkpoints) is None:
            raise ValueError("observed or attempted anchor disagrees with local history")
    if observed == proposed:
        return "EXACT_ENVELOPE_OBSERVED"
    if current["count"] == proposal["count"]:
        return "SAME_CHECKPOINT_OBSERVED"
    if current["count"] > proposal["count"]:
        return "LATER_CHECKPOINT_OBSERVED"
    return "EARLIER_CHECKPOINT_OBSERVED"


def _validate_migration_payload(payload: dict[str, Any], key: bytes,
                                ledger_id: str, destination_id: str) -> None:
    _check_structure(payload)
    if (set(payload) != {"schema", "key_id", "ledger_id", "destination_id",
                         "operation_id", "checkpoint", "expires_at"}
            or payload["schema"] != "apedp.migration-permit/v1"):
        raise ValueError("invalid migration permit payload")
    for value in (payload["key_id"], payload["ledger_id"], payload["destination_id"]):
        if type(value) is not str or not 1 <= len(value) <= 256:
            raise ValueError("invalid migration identity")
    if payload["ledger_id"] != ledger_id or payload["destination_id"] != destination_id:
        raise ValueError("migration permit identity mismatch")
    if (type(payload["operation_id"]) is not str
            or re.fullmatch(r"[0-9a-f]{32}", payload["operation_id"]) is None
            or type(payload["expires_at"]) is not int or payload["expires_at"] <= 0):
        raise ValueError("invalid migration operation or expiry")
    authenticate_checkpoint(payload["checkpoint"], ledger_id=ledger_id, key=key)


class MigrationAuthority(Protocol):
    """External authenticated authority, not a local trust implementation.

    Reservation MUST atomically check the signed permit, current authoritative
    checkpoint, enrolled destination identity, key policy, authoritative clock,
    and one-use operation state. A path is a locator, not an identity proof.
    A lost acknowledgement must not make an operation reusable.

    Confirmation MUST independently inspect durable destination evidence and
    atomically finalize the reserved operation, or confirm an already-finalized
    matching operation. It must not trust a caller-asserted commit. Production
    adapters require independent monotonic storage, authenticated transport,
    destination enrollment/fencing and a bounded request policy.
    """

    def reserve_migration(self, permit: dict[str, Any], *, destination_id: str, path: Path) -> bool:
        ...

    def confirm_migration(self, permit: dict[str, Any], *, destination_id: str, path: Path) -> bool:
        ...


@dataclass(frozen=True)
class MigrationAuthorization:
    authority: MigrationAuthority
    keyring: AnchorKeyring
    permit: dict[str, Any]
    ledger_id: str
    destination_id: str


def _migration_snapshot(migration: MigrationAuthorization, *, for_reservation: bool = False
                        ) -> tuple[dict[str, Any], dict[str, Any], tuple[str, str]]:
    permit = json.loads(_canonical(migration.permit))
    payload = migration.keyring.verify_migration_permit(
        permit, ledger_id=migration.ledger_id, destination_id=migration.destination_id,
        for_reservation=for_reservation,
    )
    marker = (payload["operation_id"], hashlib.sha256(_canonical(permit)).hexdigest())
    return permit, payload, marker


def _legacy_migration_state(db: sqlite3.Connection, checkpoint: dict[str, Any]) -> tuple[int, str]:
    """Audit the complete legacy snapshot under the caller's transaction."""
    _validate_memory_schema(db, 0)
    count, head = 0, "0" * 64
    for digest, body in db.execute(_RECEIPT_SCAN):
        record = _decode_record(body)
        if not verify_receipt(record) or record["digest"] != digest:
            raise ValueError("invalid legacy receipt; preserve original database for quarantine")
        count += 1
        head = _chain_step(head, count, digest)
    expected = {"schema": "apedp.counterfactual-checkpoint/v1", "count": count, "head": head}
    if _canonical(expected) != _canonical(checkpoint):
        raise ValueError("legacy migration checkpoint mismatch")
    return count, head


def _destination_identity(path: Path) -> tuple[int, int]:
    """Detect ordinary path replacement; this is not trusted enrollment or fencing."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _require_destination_identity(path: Path, expected: tuple[int, int]) -> None:
    try:
        current = _destination_identity(path)
    except OSError as exc:
        raise ValueError("migration destination unavailable") from exc
    if current != expected:
        raise ValueError("migration destination identity changed")


def _validate_confirmed_destination(
    path: Path, identity: tuple[int, int], marker: tuple[str, str], checkpoint: dict[str, Any],
) -> None:
    """Audit one read-only snapshot and check ordinary destination replacement."""
    _require_destination_identity(path, identity)
    with closing(_open_existing(path, read_only=True)) as db, db:
        db.execute("BEGIN")
        _validate_memory_schema(db, 2)
        if _read_migration_marker(db) != marker:
            raise ValueError("migration marker does not match permit")
        if not _verify_prefix_transaction(db, checkpoint):
            raise ValueError("migration history does not extend permit checkpoint")
        _require_destination_identity(path, identity)


def migrate_legacy_memory(path: str | Path, *, migration: MigrationAuthorization) -> CounterfactualMemory:
    """One-shot v0→v2 migration with durable operation marker.

    Audit before reservation, release all SQLite locks for the authority call,
    then audit again under the write lock. A changed destination leaves the
    reservation uncertain; no automatic abort/retry or local monotonic-authority
    claim is made. If v2 committed, reopen with the same authorization to reconcile.
    """
    destination = Path(path).resolve(strict=True)
    permit, payload, marker = _migration_snapshot(migration, for_reservation=True)
    identity = _destination_identity(destination)
    with closing(_open_existing(destination)) as db:
        with db:
            db.execute("BEGIN")
            _legacy_migration_state(db, payload["checkpoint"])
        _require_destination_identity(destination, identity)
        # No SQLite transaction is active across external authority calls.
        if migration.authority.reserve_migration(
            json.loads(_canonical(permit)), destination_id=migration.destination_id, path=destination,
        ) is not True:
            raise ValueError("migration permit reservation unavailable or rejected")
        _require_destination_identity(destination, identity)
        with db:
            db.execute("BEGIN IMMEDIATE")
            _require_destination_identity(destination, identity)
            count, head = _legacy_migration_state(db, payload["checkpoint"])
            db.execute(_CHAIN_DDL)
            db.execute(_MIGRATION_DDL)
            db.execute("INSERT INTO chain_state VALUES (1, ?, ?)", (count, head))
            db.execute("INSERT INTO migration_marker VALUES (1, ?, ?)", marker)
            db.execute("PRAGMA user_version=2")
            _validate_memory_schema(db, 2)
            _require_destination_identity(destination, identity)
    # This is deliberately outside the SQLite write transaction. Reopening with
    # the same authorization can reconcile a lost confirmation acknowledgement.
    return CounterfactualMemory(destination, migration=MigrationAuthorization(
        migration.authority, migration.keyring, permit, migration.ledger_id, migration.destination_id,
    ))
