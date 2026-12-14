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


def inspect_legacy_receipts(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read-only quarantine inventory; hashes are not provenance authentication."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        for rowid, digest, body in db.execute(
            "SELECT rowid, digest, CASE WHEN length(CAST(body AS BLOB)) <= 16384 "
            "THEN body ELSE NULL END FROM receipts ORDER BY rowid"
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


_RECEIPTS_DDL = "CREATE TABLE receipts (digest TEXT PRIMARY KEY, body TEXT NOT NULL)"
_CHAIN_DDL = ("CREATE TABLE chain_state "
              "(id INTEGER PRIMARY KEY CHECK(id=1), count INTEGER NOT NULL, head TEXT NOT NULL)")
_ANCHORS_DDL = "CREATE TABLE anchors (ledger_id TEXT PRIMARY KEY, body TEXT NOT NULL)"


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
            "SELECT type, name, tbl_name, sql FROM main.sqlite_master ORDER BY type, name"
        )
    )


@lru_cache(maxsize=2)
def _expected_memory_schema(version: int) -> tuple[tuple[str, str, str, tuple[str, ...] | None], ...]:
    # Ask the same SQLite runtime to generate its implicit primary-key index.
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(_RECEIPTS_DDL)
        if version == 1:
            db.execute(_CHAIN_DDL)
        return _memory_schema(db)


def _validate_memory_schema(db: sqlite3.Connection, version: int, *, allow_empty: bool = False) -> None:
    """Check the allowlisted schema within the caller's current transaction.

    This is local structural integrity, not external authentication. Other
    historical DDL variants must be reviewed before they can be migrated.
    """
    if version not in (0, 1) or db.execute("PRAGMA main.user_version").fetchone()[0] != version:
        raise ValueError("unexpected memory schema version")
    actual = _memory_schema(db)
    if version == 0 and allow_empty and not actual:
        return
    if actual != _expected_memory_schema(version):
        raise ValueError("unexpected memory schema")
    if version == 1:
        rows = db.execute("SELECT id, count, head FROM main.chain_state LIMIT 2").fetchall()
        if not rows:
            raise ValueError("missing initialized chain state")
        if len(rows) != 1:
            raise ValueError("invalid chain state cardinality")
        ident, count, head = rows[0]
        if (type(ident) is not int or ident != 1 or type(count) is not int or count < 0
                or type(head) is not str or re.fullmatch(r"[0-9a-f]{64}", head) is None):
            raise ValueError("invalid chain state")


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
                 ledger_id: str | None = None) -> None:
        self.path = Path(path)
        migrating = legacy_authority is not None or legacy_keyring is not None or ledger_id is not None
        connection = _open_existing(self.path) if migrating else sqlite3.connect(self.path)
        with closing(connection) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("unsupported memory schema version")
            tables = {row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
            if version == 0 and "chain_state" in tables:
                raise ValueError("legacy version conflicts with initialized chain state")
            if version == 1 and not {"receipts", "chain_state"} <= tables:
                raise ValueError("missing initialized memory table")
            legacy = version == 0 and "receipts" in tables
            _validate_memory_schema(db, version, allow_empty=version == 0 and not legacy)
            legacy_checkpoint = None
            if legacy:
                if legacy_authority is None or legacy_keyring is None or not ledger_id:
                    raise ValueError("legacy migration requires authenticated authority checkpoint")
                envelope = legacy_authority.read(ledger_id)
                verified = legacy_keyring.verify(envelope, ledger_id=ledger_id)
                legacy_checkpoint = verified["payload"]["checkpoint"]
            elif legacy_authority is not None or legacy_keyring is not None or ledger_id is not None:
                raise ValueError("migration authorization supplied for nonlegacy database")
            if version == 1:
                return
            db.execute(
                "CREATE TABLE IF NOT EXISTS receipts "
                "(digest TEXT PRIMARY KEY, body TEXT NOT NULL)"
            )

            db.execute("CREATE TABLE IF NOT EXISTS chain_state "
                       "(id INTEGER PRIMARY KEY CHECK(id=1), count INTEGER NOT NULL, head TEXT NOT NULL)")
            if db.execute("SELECT id FROM chain_state").fetchone() is None:
                if version == 1:
                    raise ValueError("missing initialized chain state")
                count, head = 0, "0" * 64
                for digest, body in db.execute("SELECT digest, CASE WHEN length(CAST(body AS BLOB)) <= 16384 THEN body ELSE NULL END FROM receipts ORDER BY rowid"):
                    record = _decode_record(body)
                    if not verify_receipt(record) or record["digest"] != digest:
                        raise ValueError("invalid legacy receipt; preserve original database for quarantine")
                    count += 1
                    head = _chain_step(head, count, digest)
                if legacy:
                    expected = {"schema": "apedp.counterfactual-checkpoint/v1",
                                "count": count, "head": head}
                    if _canonical(legacy_checkpoint) != _canonical(expected):
                        raise ValueError("legacy migration checkpoint mismatch")
                db.execute("INSERT INTO chain_state VALUES (1, ?, ?)", (count, head))
            db.execute("PRAGMA user_version=1")
            _validate_memory_schema(db, 1)

    @staticmethod
    def _audit_transaction(db: sqlite3.Connection) -> tuple[int, str]:
        count, head = 0, "0" * 64
        for digest, body in db.execute("SELECT digest, CASE WHEN length(CAST(body AS BLOB)) <= 16384 THEN body ELSE NULL END FROM receipts ORDER BY rowid"):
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
            _validate_memory_schema(db, 1)
            count, head = self._audit_transaction(db)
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
            _validate_memory_schema(db, 1)
            count, head = db.execute("SELECT count, head FROM chain_state WHERE id=1").fetchone()
        return {"schema": "apedp.counterfactual-checkpoint/v1", "count": count, "head": head}

    def iter_receipts(self) -> Iterator[dict[str, Any]]:
        """Stream a consistent read transaction; reject corrupt records."""
        with closing(_open_existing(self.path, read_only=True)) as db, db:
            db.execute("BEGIN")
            _validate_memory_schema(db, 1)
            for digest, body in db.execute(
                "SELECT digest, CASE WHEN length(CAST(body AS BLOB)) <= 16384 THEN body ELSE NULL END FROM receipts ORDER BY rowid"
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
        if not isinstance(checkpoint, dict):
            return False
        count = checkpoint.get("count")
        if type(count) is not int or count < 0:
            return False
        head = "0" * 64
        index = 0
        matched = count == 0 and checkpoint == {
            "schema": "apedp.counterfactual-checkpoint/v1", "count": 0, "head": head,
        }
        try:
            with closing(_open_existing(self.path, read_only=True)) as db, db:
                db.execute("BEGIN")
                _validate_memory_schema(db, 1)
                for digest, body in db.execute(
                    "SELECT digest, CASE WHEN length(CAST(body AS BLOB)) <= 16384 "
                    "THEN body ELSE NULL END FROM receipts ORDER BY rowid"
                ):
                    record = _decode_record(body)
                    if not verify_receipt(record) or record["digest"] != digest:
                        return False
                    index += 1
                    head = _chain_step(head, index, digest)
                    if index == count:
                        matched = checkpoint == {
                            "schema": "apedp.counterfactual-checkpoint/v1", "count": count, "head": head,
                        }
                state = db.execute("SELECT count, head FROM chain_state WHERE id=1").fetchone()
                return bool(matched and state == (index, head))
        except (ValueError, TypeError, sqlite3.DatabaseError, OverflowError):
            return False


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
    count, head = 0, "0" * 64
    matched = old["count"] == 0 and old["head"] == head
    with closing(_open_existing(store.path, read_only=True)) as db, db:
        db.execute("BEGIN")
        _validate_memory_schema(db, 1)
        for digest, body in db.execute("SELECT digest, CASE WHEN length(CAST(body AS BLOB)) <= 16384 THEN body ELSE NULL END FROM receipts ORDER BY rowid"):
            record = _decode_record(body)
            if not verify_receipt(record) or record["digest"] != digest:
                raise ValueError("invalid stored receipt")
            count += 1
            head = _chain_step(head, count, digest)
            if count == old["count"]:
                matched = head == old["head"]
        if not matched:
            raise ValueError("history does not extend trusted anchor")
        if db.execute("SELECT count, head FROM chain_state WHERE id=1").fetchone() != (count, head):
            raise ValueError("chain state disagrees with receipt history")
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
    previous = authority.read(ledger_id)
    updated = advance_authenticated_anchor(
        memory, previous, ledger_id=ledger_id, key=key,
    )
    if not authority.compare_and_swap(ledger_id, previous, updated):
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
    if not authority.compare_and_swap(ledger_id, previous, updated):
        raise ValueError("trusted authority rejected keyed publication")
    return updated
