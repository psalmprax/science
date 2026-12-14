import hashlib
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from apedp_dyn.discovery_l2 import counterfactual_memory as memory_module
from apedp_dyn.discovery_l2.counterfactual_memory import (
    AnchorKeyring,
    CounterfactualMemory,
    ExternalAnchorStore,
    MigrationAuthorization,
    _canonical,
    advance_authenticated_anchor,
    authenticate_checkpoint,
    history_checkpoint,
    inspect_legacy_receipts,
    make_receipt,
    migrate_legacy_memory,
    publish_keyed_anchor,
    publish_trusted_anchor,
    verify_authenticated_prefix,
    verify_history,
    verify_receipt,
)


def receipt():
    return make_receipt(dataset_digest="a"*64, revision="b"*40, cpu_seconds=0.1,
                        report={"schema": "apedp.conditioning-diagnostic/v1",
                                "scope": "DEVELOPMENT_IN_SAMPLE", "promotion": None,
                                "rows": 4, "columns": 2, "causal_claim": None,
                                "baseline": {"status": "UNRESOLVED"},
                                "alternative": {"status": "UNRESOLVED"}})


def test_receipt_integrity():
    r = receipt()
    assert verify_receipt(r)
    assert r == receipt()
    assert r["payload"]["provenance_verified"] is False
    r["payload"]["cpu_seconds"] = 2
    assert not verify_receipt(r)


def test_reject_promotion():
    with pytest.raises(ValueError):
        make_receipt(dataset_digest="a"*64, revision="b"*40, cpu_seconds=0,
                     report={"schema": "apedp.conditioning-diagnostic/v1",
                             "scope": "DEVELOPMENT_IN_SAMPLE", "promotion": "law"})


def test_persistence_and_duplicate(tmp_path):
    path = tmp_path / "memory.sqlite"
    store = CounterfactualMemory(path)
    r = receipt()
    assert store.append(r)
    assert not store.append(r)
    assert CounterfactualMemory(path).replay() == [r]


def test_corrupt_storage_rejected(tmp_path):
    path = tmp_path / "memory.sqlite"
    store = CounterfactualMemory(path)
    store.append(receipt())
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE receipts SET body = ?", ("{}",))
    with pytest.raises(ValueError):
        store.replay()


def test_invalid_receipt_not_persisted(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    with pytest.raises(ValueError):
        store.append({})
    assert store.replay() == []


def test_checkpoint_detects_deletion_and_reordering():
    first = receipt()
    second = make_receipt(dataset_digest="c"*64, revision="b"*40,
                          cpu_seconds=0.2, report=first["payload"]["report"])
    records = [first, second]
    checkpoint = history_checkpoint(records)
    assert verify_history(records, checkpoint)
    assert not verify_history(records[::-1], checkpoint)
    assert not verify_history(records[:1], checkpoint)
    assert not verify_history(records[1:], checkpoint)
    assert not verify_history([first, first], checkpoint)


def test_empty_checkpoint():
    assert verify_history([], history_checkpoint([]))


def test_streaming_checkpoint_and_prefix(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    first = receipt()
    store.append(first)
    checkpoint = store.checkpoint()
    assert checkpoint == history_checkpoint([first])
    second = make_receipt(dataset_digest="c"*64, revision="b"*40,
                          cpu_seconds=0.2, report=first["payload"]["report"])
    store.append(second)
    assert store.verify_prefix(checkpoint)
    assert store.checkpoint() == history_checkpoint([first, second])
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("DELETE FROM receipts WHERE digest = ?", (first["digest"],))
    assert not store.verify_prefix(checkpoint)


def test_concurrent_chain_updates(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    records = [make_receipt(dataset_digest=f"{i:064x}", revision="b"*40,
                            cpu_seconds=0.1, report=receipt()["payload"]["report"])
               for i in range(20)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(store.append, records))
        assert not any(pool.map(store.append, records))
    assert store.stored_checkpoint() == store.checkpoint()
    assert store.stored_checkpoint()["count"] == 20
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("DELETE FROM receipts WHERE digest=?", (records[0]["digest"],))
    assert store.stored_checkpoint() != store.checkpoint()


def test_missing_initialized_chain_rejected(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    store.append(receipt())
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("DELETE FROM chain_state")
    with pytest.raises(ValueError, match="missing initialized chain"):
        CounterfactualMemory(store.path)


def test_failed_chain_update_rolls_back_receipt(tmp_path, monkeypatch):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    before = store.stored_checkpoint()
    connect = sqlite3.connect

    def deny_update(action, arg1, arg2, database, source):
        if action == sqlite3.SQLITE_UPDATE and arg1 == "chain_state":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def restricted_connect(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_authorizer(deny_update)
        return db

    # Inject a real SQL failure after receipt insertion without installing a
    # trigger, which the schema guard must reject before any write.
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", restricted_connect)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            store.append(receipt())
    assert store.replay() == []
    assert store.stored_checkpoint() == before


@pytest.mark.parametrize("ddl", [
    "CREATE TRIGGER suppress_receipt BEFORE INSERT ON receipts BEGIN SELECT RAISE(IGNORE); END",
    "CREATE INDEX unexpected ON receipts(body)",
    "CREATE VIEW unexpected AS SELECT * FROM receipts",
    "CREATE TABLE unexpected (body TEXT)",
    "ALTER TABLE receipts ADD COLUMN extra TEXT",
    "ALTER TABLE chain_state ADD COLUMN extra TEXT",
])
def test_unexpected_schema_rejected_on_reopen_and_existing_handle(tmp_path, ddl):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    key = b"k" * 32
    anchor = authenticate_checkpoint(store.checkpoint(), ledger_id="study", key=key)
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute(ddl)
    before = store.path.read_bytes()
    for operation in (
        lambda: CounterfactualMemory(store.path),
        lambda: store.append(receipt()),
        store.replay,
        store.stored_checkpoint,
        store.checkpoint,
        lambda: advance_authenticated_anchor(store, anchor, ledger_id="study", key=key),
    ):
        with pytest.raises(ValueError, match="unexpected memory schema"):
            operation()
    assert not store.verify_prefix(history_checkpoint([]))
    assert store.path.read_bytes() == before


@pytest.mark.parametrize("ddl", [
    "CREATE TABLE receipts (digest TEXT, body TEXT NOT NULL)",
    "CREATE TABLE receipts (digest TEXT PRIMARY KEY, bodyTEXT NOT NULL)",
])
def test_legacy_schema_constraints_rejected_without_writing(tmp_path, ddl):
    path = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(ddl)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="unexpected memory schema"):
        CounterfactualMemory(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("statement", [
    "UPDATE chain_state SET count=-1",
    "UPDATE chain_state SET count='invalid'",
    "UPDATE chain_state SET head='not-a-hash'",
])
def test_invalid_chain_metadata_rejected(tmp_path, statement):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute(statement)
    before = store.path.read_bytes()
    with pytest.raises(ValueError, match="invalid chain state"):
        store.append(receipt())
    with pytest.raises(ValueError, match="invalid chain state"):
        store.stored_checkpoint()
    assert store.path.read_bytes() == before


def test_append_rejects_corrupted_history(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    store.append(receipt())
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("DELETE FROM receipts")
    with pytest.raises(ValueError, match="chain state disagrees"):
        store.append(receipt())
    assert store.replay() == []


def test_authenticated_anchor(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    store.append(receipt())
    key = b"k" * 32
    anchor = authenticate_checkpoint(store.checkpoint(), ledger_id="study-a", key=key)
    assert verify_authenticated_prefix(store, anchor, ledger_id="study-a", key=key)
    assert not verify_authenticated_prefix(store, anchor, ledger_id="study-b", key=key)
    assert not verify_authenticated_prefix(store, anchor, ledger_id="study-a", key=b"x"*32)
    anchor["payload"]["checkpoint"]["count"] = 0
    assert not verify_authenticated_prefix(store, anchor, ledger_id="study-a", key=key)


def test_anchor_advancement_rejects_rollback(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    key = b"k" * 32
    empty = authenticate_checkpoint(store.checkpoint(), ledger_id="study", key=key)
    store.append(receipt())
    latest = advance_authenticated_anchor(store, empty, ledger_id="study", key=key)
    assert latest["payload"]["checkpoint"]["count"] == 1
    assert advance_authenticated_anchor(store, latest, ledger_id="study", key=key) == latest
    replacement = CounterfactualMemory(tmp_path / "replacement.sqlite")
    with pytest.raises(ValueError, match="does not extend"):
        advance_authenticated_anchor(replacement, latest, ledger_id="study", key=key)
    replacement.append(make_receipt(dataset_digest="c"*64, revision="b"*40,
                                    cpu_seconds=0.1, report=receipt()["payload"]["report"]))
    with pytest.raises(ValueError, match="does not extend"):
        advance_authenticated_anchor(replacement, latest, ledger_id="study", key=key)


def test_external_anchor_compare_and_swap(tmp_path):
    memory = CounterfactualMemory(tmp_path / "memory.sqlite")
    with pytest.raises(ValueError, match="separate"):
        ExternalAnchorStore(memory.path, memory)
    path = tmp_path / "anchor.sqlite"
    anchors = ExternalAnchorStore(path, memory)
    key = b"k"*32
    anchors.initialize(ledger_id="study", key=key)
    old = anchors.read("study")
    memory.append(receipt())
    new = anchors.advance(memory, old, ledger_id="study", key=key)
    assert ExternalAnchorStore(path, memory).read("study") == new
    with pytest.raises(ValueError, match="stale"):
        anchors.advance(memory, old, ledger_id="study", key=key)
    assert anchors.read("study") == new


def test_trusted_authority_publication(tmp_path):
    memory = CounterfactualMemory(tmp_path / "memory.sqlite")
    key = b"k" * 32

    class TestAuthority:
        current = authenticate_checkpoint(memory.checkpoint(), ledger_id="study", key=key)
        reject = False

        def read(self, ledger_id):
            assert ledger_id == "study"
            return self.current

        def compare_and_swap(self, ledger_id, expected, updated):
            if self.reject or expected != self.current:
                return False
            self.current = updated
            return True

    authority = TestAuthority()
    memory.append(receipt())
    latest = publish_trusted_anchor(memory, authority, ledger_id="study", key=key)
    assert latest["payload"]["checkpoint"]["count"] == 1
    authority.reject = True
    with pytest.raises(ValueError, match="rejected publication"):
        publish_trusted_anchor(memory, authority, ledger_id="study", key=key)
    rolled_back = CounterfactualMemory(tmp_path / "rollback.sqlite")
    with pytest.raises(ValueError, match="does not extend"):
        publish_trusted_anchor(rolled_back, authority, ledger_id="study", key=key)


def test_key_rotation_and_revocation(tmp_path):
    memory = CounterfactualMemory(tmp_path / "memory.sqlite")
    keys = {"old": b"a"*32, "new": b"b"*32}
    old = AnchorKeyring(keys, active="old").sign(memory.checkpoint(), ledger_id="study")
    memory.append(receipt())
    rotated = AnchorKeyring(keys, active="new")
    new = rotated.advance(memory, old, ledger_id="study")
    assert new["payload"]["key_id"] == "new"
    assert rotated.verify(new, ledger_id="study")["payload"]["checkpoint"]["count"] == 1
    revoked = AnchorKeyring(keys, active="new", revoked=frozenset({"old"}))
    with pytest.raises(ValueError, match="revoked"):
        revoked.verify(old, ledger_id="study")
    assert revoked.verify(new, ledger_id="study")
    new["payload"]["key_id"] = "old"
    with pytest.raises(ValueError):
        rotated.verify(new, ledger_id="study")


def test_keyed_authority_publication(tmp_path):
    memory = CounterfactualMemory(tmp_path / "memory.sqlite")
    keys = {"old": b"a"*32, "new": b"b"*32}
    initial = AnchorKeyring(keys, active="old").sign(memory.checkpoint(), ledger_id="study")

    class Authority:
        current = initial
        reject = False

        def read(self, ledger_id):
            return self.current

        def compare_and_swap(self, ledger_id, expected, updated):
            if self.reject or expected != self.current:
                return False
            self.current = updated
            return True

    authority = Authority()
    memory.append(receipt())
    revoked = AnchorKeyring(keys, active="new", revoked=frozenset({"old"}))
    with pytest.raises(ValueError, match="revoked"):
        publish_keyed_anchor(memory, authority, ledger_id="study", keyring=revoked)
    assert authority.current == initial
    rotated = AnchorKeyring(keys, active="new")
    new = publish_keyed_anchor(memory, authority, ledger_id="study", keyring=rotated)
    assert new["payload"]["key_id"] == "new"
    assert revoked.verify(new, ledger_id="study")["payload"]["checkpoint"]["count"] == 1
    authority.reject = True
    with pytest.raises(ValueError, match="rejected keyed"):
        publish_keyed_anchor(memory, authority, ledger_id="study", keyring=revoked)
    assert authority.current == new


@pytest.mark.parametrize("field,value", [
    ("rows", 0), ("columns", True), ("causal_claim", "proved"),
    ("promotion", "law"), ("baseline", {"status": "MEASURED", "rank": 3,
                                         "residual_rms": 0.0, "condition": 1.0}),
    ("alternative", {"status": "MEASURED", "rank": 1,
                     "residual_rms": float("nan"), "condition": 1.0}),
    ("unexpected", True),
])
def test_strict_diagnostic_schema(field, value):
    report = receipt()["payload"]["report"]
    report[field] = value
    with pytest.raises(ValueError):
        make_receipt(dataset_digest="a"*64, revision="b"*40,
                     cpu_seconds=0.1, report=report)


def test_oversized_stored_receipt_rejected(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    store.append(receipt())
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE receipts SET body=?", ("x" * 20000,))
    with pytest.raises(ValueError, match="oversized"):
        store.replay()


def test_boolean_cpu_cost_rejected():
    with pytest.raises(ValueError):
        make_receipt(dataset_digest="a"*64, revision="b"*40,
                     cpu_seconds=True, report=receipt()["payload"]["report"])


def test_atomic_batch_order_and_duplicates(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    first = receipt()
    second = make_receipt(dataset_digest="c"*64, revision="b"*40,
                          cpu_seconds=0.2, report=first["payload"]["report"])
    assert store.append_batch([first, second, first]) == 2
    assert store.replay() == [first, second]
    assert store.stored_checkpoint() == history_checkpoint([first, second])
    assert store.append_batch([second, first]) == 0
    with pytest.raises(ValueError):
        store.append_batch([first, {}])
    with pytest.raises(ValueError):
        store.append_batch([first] * 257)
    assert store.replay() == [first, second]


def test_batch_rollback_after_partial_insert(tmp_path, monkeypatch):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    first = receipt()
    second = make_receipt(dataset_digest="c"*64, revision="b"*40,
                          cpu_seconds=0.2, report=first["payload"]["report"])
    before = store.stored_checkpoint()
    chain_step = memory_module._chain_step

    def fail_second(head, index, digest):
        if index == 2:
            raise RuntimeError("injected failure after second insert")
        return chain_step(head, index, digest)

    with monkeypatch.context() as patch:
        patch.setattr(memory_module, "_chain_step", fail_second)
        with pytest.raises(RuntimeError, match="injected failure"):
            store.append_batch([first, second])
    assert store.replay() == []
    assert store.stored_checkpoint() == before
    assert store.append_batch([first, second]) == 2
    assert store.checkpoint() == store.stored_checkpoint()


def test_canonical_structure_limits():
    nested = None
    for _ in range(25):
        nested = [nested]
    cyclic = []
    cyclic.append(cyclic)
    for value in (nested, cyclic, [None] * 4096, 1 << 1024, "a" * 16385):
        with pytest.raises(ValueError):
            _canonical(value)


def test_canonical_encoding_compatibility():
    import json

    value = receipt()
    expected = json.dumps(value, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    assert _canonical(value) == expected
    assert _canonical({"a": 1 << 1023})
    with pytest.raises(ValueError, match="oversized record"):
        _canonical("\u2603" * 3000)


def test_read_only_quarantine_inventory(tmp_path):
    path = tmp_path / "legacy.sqlite"
    current = receipt()
    legacy = receipt()["payload"]
    legacy["report"]["schema"] = "legacy/unknown"
    digest = hashlib.sha256(_canonical(legacy)).hexdigest()
    old = {"payload": legacy, "digest": digest}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE receipts (digest TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.executemany("INSERT INTO receipts VALUES (?, ?)", [
            (current["digest"], _canonical(current).decode()),
            (digest, _canonical(old).decode()),
            ("bad", "{}"),
            ("large", "x" * 20000),
            ("forged", _canonical(current).decode()),
        ])
    before = path.read_bytes()
    inventory = list(inspect_legacy_receipts(path))
    assert [row["status"] for row in inventory] == [
        "CURRENT_SCHEMA_VALID", "HASH_MATCH_SCHEMA_REJECTED",
        "CORRUPT_OR_UNREADABLE", "CORRUPT_OR_UNREADABLE", "CORRUPT_OR_UNREADABLE",
    ]
    assert all(row["promotion"] is None and not row["provenance_verified"] for row in inventory)
    assert path.read_bytes() == before


def test_quarantine_missing_database_not_created(tmp_path):
    path = tmp_path / "missing.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        list(inspect_legacy_receipts(path))
    assert not path.exists()


def test_schema_downgrade_marker_rejected(tmp_path):
    path = tmp_path / "memory.sqlite"
    store = CounterfactualMemory(path)
    store.append(receipt())
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA user_version=0")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="legacy version conflicts"):
        CounterfactualMemory(path)
    assert path.read_bytes() == before


class _MigrationAuthorityFixture:
    """Durable local test double, not a production or independent authority."""

    def __init__(self, path):
        self.path = Path(path)
        self.keyring = AnchorKeyring({"k": b"k" * 32}, active="k")
        self.now = 100

    def initialize(self, destination, checkpoint):
        permit = self.keyring.sign_migration_permit(
            checkpoint, ledger_id="study", destination_id="A", operation_id="a" * 32,
            expires_at=200,
        )
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE operation (permit TEXT, destination TEXT, state TEXT, checkpoint TEXT)")
            db.execute("INSERT INTO operation VALUES (?, ?, 'ISSUED', ?)",
                       (_canonical(permit).decode(), str(destination.resolve()),
                        _canonical(checkpoint).decode()))
        return permit

    def permit(self):
        with closing(sqlite3.connect(self.path)) as db:
            return json.loads(db.execute("SELECT permit FROM operation").fetchone()[0])

    def status(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT state FROM operation").fetchone()[0]

    def _checked_row(self, db, permit, destination_id, path):
        row = db.execute("SELECT permit, destination, state FROM operation").fetchone()
        if (row is None or row[0] != _canonical(permit).decode()
                or destination_id != "A" or row[1] != str(path.resolve())):
            return None
        return row

    def reserve_migration(self, permit, *, destination_id, path):
        payload = self.keyring.verify_migration_permit(
            permit, ledger_id="study", destination_id=destination_id, for_reservation=True,
        )
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._checked_row(db, permit, destination_id, path)
            current = db.execute("SELECT checkpoint FROM operation").fetchone()
            if (row is None or row[2] != "ISSUED" or self.now >= payload["expires_at"]
                    or current != (_canonical(payload["checkpoint"]).decode(),)):
                return False
            return db.execute("UPDATE operation SET state='PREPARED' WHERE state='ISSUED'").rowcount == 1

    def confirm_migration(self, permit, *, destination_id, path):
        payload = self.keyring.verify_migration_permit(
            permit, ledger_id="study", destination_id=destination_id,
        )
        marker = (payload["operation_id"], hashlib.sha256(_canonical(permit)).hexdigest())
        with closing(sqlite3.connect(self.path)) as auth, auth:
            auth.execute("BEGIN IMMEDIATE")
            row = self._checked_row(auth, permit, destination_id, path)
            if row is None or row[2] not in ("PREPARED", "COMMITTED"):
                return False
            with closing(memory_module._open_existing(path, read_only=True)) as db, db:
                db.execute("BEGIN")
                memory_module._validate_memory_schema(db, 2)
                if memory_module._read_migration_marker(db) != marker:
                    return False
                if not memory_module._verify_prefix_transaction(db, payload["checkpoint"]):
                    return False
                if row[2] == "PREPARED":
                    state = db.execute("SELECT count, head FROM chain_state WHERE id=1").fetchone()
                    cp = payload["checkpoint"]
                    if state != (cp["count"], cp["head"]):
                        return False
            if row[2] == "PREPARED":
                return auth.execute(
                    "UPDATE operation SET state='COMMITTED' WHERE state='PREPARED'"
                ).rowcount == 1
            return True


def _legacy_file(path, record):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE receipts (digest TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("INSERT INTO receipts VALUES (?, ?)",
                   (record["digest"], _canonical(record).decode()))


def _migration_context(authority, permit, *, ledger="study", destination="A", keyring=None):
    return MigrationAuthorization(
        authority, keyring or authority.keyring, permit, ledger, destination,
    )


def _migration_fixture(tmp_path, *, checkpoint=None):
    path = tmp_path / "legacy.sqlite"
    record = receipt()
    _legacy_file(path, record)
    authority = _MigrationAuthorityFixture(tmp_path / "authority.sqlite")
    permit = authority.initialize(
        path, history_checkpoint([record]) if checkpoint is None else checkpoint,
    )
    return path, record, authority, permit


def test_checkpoint_only_migration_is_rejected_without_writing(tmp_path):
    path, record, authority, permit = _migration_fixture(tmp_path)
    before = path.read_bytes()

    class OldAuthority:
        def read(self, ledger_id):
            raise AssertionError("checkpoint-only authorization must not be used")

    with pytest.raises(ValueError, match="single-use permit"):
        CounterfactualMemory(path)
    with pytest.raises(ValueError, match="single-use permit"):
        CounterfactualMemory(path, legacy_authority=OldAuthority(),
                             legacy_keyring=authority.keyring, ledger_id="study")
    assert path.read_bytes() == before
    assert authority.status() == "ISSUED"
    store = migrate_legacy_memory(path, migration=_migration_context(authority, permit))
    assert store.stored_checkpoint() == history_checkpoint([record])
    assert store.replay() == [record]
    assert authority.status() == "COMMITTED"
    with pytest.raises(ValueError, match="requires authority confirmation"):
        CounterfactualMemory(path)
    reopened = CounterfactualMemory(path, migration=_migration_context(authority, permit))
    assert reopened.replay() == [record]
    extra = make_receipt(dataset_digest="c" * 64, revision="b" * 40,
                         cpu_seconds=0.1, report=record["payload"]["report"])
    assert reopened.append(extra)
    reopened = CounterfactualMemory(path, migration=_migration_context(authority, permit))
    assert reopened.replay() == [record, extra]


def test_migration_checkpoint_mismatch_preserves_legacy_bytes(tmp_path):
    path, _, authority, permit = _migration_fixture(tmp_path, checkpoint=history_checkpoint([]))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        migrate_legacy_memory(path, migration=_migration_context(authority, permit))
    assert path.read_bytes() == before
    assert authority.status() == "ISSUED"


@pytest.mark.parametrize("case", ["ledger", "destination", "key", "revoked", "inactive", "mac", "expired"])
def test_migration_invalid_permit_fails_closed(tmp_path, case):
    path, _, authority, permit = _migration_fixture(tmp_path)
    before = path.read_bytes()
    kwargs = {}
    if case == "ledger":
        kwargs["ledger"] = "other"
    elif case == "destination":
        kwargs["destination"] = "B"
    elif case == "key":
        kwargs["keyring"] = AnchorKeyring({"k": b"x" * 32}, active="k")
    elif case == "revoked":
        kwargs["keyring"] = AnchorKeyring({"k": b"k" * 32, "n": b"n" * 32},
                                         active="n", revoked=frozenset({"k"}))
    elif case == "inactive":
        kwargs["keyring"] = AnchorKeyring({"k": b"k" * 32, "n": b"n" * 32}, active="n")
    elif case == "mac":
        permit["mac"] = "0" * 64
    else:
        authority.now = 200
    with pytest.raises(ValueError):
        migrate_legacy_memory(path, migration=_migration_context(authority, permit, **kwargs))
    assert path.read_bytes() == before
    assert authority.status() == "ISSUED"


def test_migration_stale_authoritative_checkpoint_rejected(tmp_path):
    path, _, authority, permit = _migration_fixture(tmp_path)
    before = path.read_bytes()
    with closing(sqlite3.connect(authority.path)) as db, db:
        db.execute("UPDATE operation SET checkpoint=?", (_canonical(history_checkpoint([])).decode(),))
    with pytest.raises(ValueError, match="reservation unavailable or rejected"):
        migrate_legacy_memory(path, migration=_migration_context(authority, permit))
    assert path.read_bytes() == before
    assert authority.status() == "ISSUED"


def test_migration_lost_reservation_acknowledgement_is_uncertain(tmp_path, monkeypatch):
    path, _, authority, permit = _migration_fixture(tmp_path)
    ctx = _migration_context(authority, permit)
    before = path.read_bytes()
    reserve = authority.reserve_migration

    def lost_ack(*args, **kwargs):
        assert reserve(*args, **kwargs)
        raise TimeoutError("lost reservation acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(authority, "reserve_migration", lost_ack)
        with pytest.raises(TimeoutError, match="lost reservation acknowledgement"):
            migrate_legacy_memory(path, migration=ctx)
    assert authority.status() == "PREPARED"
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="reservation unavailable or rejected"):
        migrate_legacy_memory(path, migration=ctx)
    assert path.read_bytes() == before


def test_migration_replay_after_destination_rollback_rejected(tmp_path):
    path, _, authority, permit = _migration_fixture(tmp_path)
    before = path.read_bytes()
    ctx = _migration_context(authority, permit)
    store = migrate_legacy_memory(path, migration=ctx)
    path.write_bytes(before)
    with pytest.raises(ValueError, match="reservation unavailable or rejected"):
        migrate_legacy_memory(path, migration=ctx)
    with pytest.raises(ValueError):
        store.replay()
    assert path.read_bytes() == before
    assert authority.status() == "COMMITTED"


def test_migration_wrong_enrolled_path_rejected(tmp_path):
    path, record, authority, permit = _migration_fixture(tmp_path)
    other = tmp_path / "other.sqlite"
    _legacy_file(other, record)
    before = other.read_bytes()
    with pytest.raises(ValueError, match="reservation unavailable or rejected"):
        migrate_legacy_memory(other, migration=_migration_context(authority, permit))
    assert other.read_bytes() == before
    assert authority.status() == "ISSUED"
    assert path.exists()


def test_migration_confirmation_failure_requires_reconciliation(tmp_path, monkeypatch):
    path, record, authority, permit = _migration_fixture(tmp_path)
    ctx = _migration_context(authority, permit)
    with monkeypatch.context() as patch:
        patch.setattr(authority, "confirm_migration", lambda *args, **kwargs: False)
        with pytest.raises(ValueError, match="confirmation unavailable or rejected"):
            migrate_legacy_memory(path, migration=ctx)
    assert authority.status() == "PREPARED"
    with pytest.raises(ValueError, match="requires authority confirmation"):
        CounterfactualMemory(path)
    with pytest.raises(ValueError, match="unexpected memory schema version"):
        migrate_legacy_memory(path, migration=ctx)
    # Expiry governs reservation, not reconciliation of a consumed reservation.
    authority.now = 300
    store = CounterfactualMemory(path, migration=ctx)
    assert store.replay() == [record]
    assert authority.status() == "COMMITTED"


def test_migration_marker_tampering_rejected_on_existing_handle(tmp_path):
    path, _, authority, permit = _migration_fixture(tmp_path)
    ctx = _migration_context(authority, permit)
    store = migrate_legacy_memory(path, migration=ctx)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE migration_marker SET permit_digest=?", ("0" * 64,))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="migration marker changed"):
        store.replay()
    with pytest.raises(ValueError, match="migration marker does not match"):
        CounterfactualMemory(path, migration=ctx)
    assert not store.verify_prefix(history_checkpoint([]))
    assert path.read_bytes() == before


def test_migrated_store_rejects_rewritten_self_consistent_history(tmp_path):
    path, record, authority, permit = _migration_fixture(tmp_path)
    ctx = _migration_context(authority, permit)
    store = migrate_legacy_memory(path, migration=ctx)
    other = make_receipt(dataset_digest="c" * 64, revision="b" * 40,
                         cpu_seconds=0.1, report=record["payload"]["report"])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE receipts SET digest=?, body=?",
                   (other["digest"], _canonical(other).decode()))
        db.execute("UPDATE chain_state SET head=?", (history_checkpoint([other])["head"],))
    with pytest.raises(ValueError, match="does not extend permit checkpoint"):
        store.replay()
    with pytest.raises(ValueError, match="does not extend permit checkpoint"):
        CounterfactualMemory(path, migration=ctx)


def test_migration_authority_reservation_concurrent_winner(tmp_path):
    path, _, authority, permit = _migration_fixture(tmp_path)

    def reserve(_):
        return authority.reserve_migration(permit, destination_id="A", path=path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(reserve, range(16))) == 1
    assert authority.status() == "PREPARED"
    # A reservation alone is not permission to open a v0 database as migrated.
    with pytest.raises(ValueError):
        CounterfactualMemory(path, migration=_migration_context(authority, permit))


@pytest.mark.parametrize("ddl", [
    "CREATE TRIGGER suppress_anchor BEFORE UPDATE ON anchors BEGIN SELECT RAISE(IGNORE); END",
    "CREATE INDEX unexpected ON anchors(body)",
    "CREATE TABLE unexpected (body TEXT)",
    "ALTER TABLE anchors ADD COLUMN extra TEXT",
])
def test_anchor_schema_tampering_rejected(tmp_path, ddl):
    memory = CounterfactualMemory(tmp_path / "memory.sqlite")
    anchors = ExternalAnchorStore(tmp_path / "anchors.sqlite", memory)
    key = b"k" * 32
    anchors.initialize(ledger_id="study", key=key)
    old = anchors.read("study")
    memory.append(receipt())
    with closing(sqlite3.connect(anchors.path)) as db, db:
        db.execute(ddl)
    before = anchors.path.read_bytes()
    for operation in (
        lambda: ExternalAnchorStore(anchors.path, memory),
        lambda: anchors.read("study"),
        lambda: anchors.initialize(ledger_id="other", key=key),
        lambda: anchors.advance(memory, old, ledger_id="study", key=key),
    ):
        with pytest.raises(ValueError, match="unexpected anchor schema"):
            operation()
    assert anchors.path.read_bytes() == before


def test_missing_existing_databases_are_not_recreated(tmp_path):
    memory = CounterfactualMemory(tmp_path / "memory.sqlite")
    anchors = ExternalAnchorStore(tmp_path / "anchors.sqlite", memory)
    key = b"k" * 32
    anchors.initialize(ledger_id="study", key=key)
    old = anchors.read("study")
    memory.path.unlink()
    anchors.path.unlink()
    for operation in (memory.replay, memory.stored_checkpoint,
                      lambda: memory.append(receipt()), lambda: anchors.read("study"),
                      lambda: anchors.initialize(ledger_id="other", key=key),
                      lambda: anchors.advance(memory, old, ledger_id="study", key=key)):
        with pytest.raises(sqlite3.OperationalError):
            operation()
    assert not memory.verify_prefix(history_checkpoint([]))
    with pytest.raises(sqlite3.OperationalError):
        CounterfactualMemory(memory.path, legacy_keyring=AnchorKeyring({"k": key}, active="k"))
    assert not memory.path.exists() and not anchors.path.exists()


def test_duplicate_stored_json_keys_rejected(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    record = receipt()
    store.append(record)
    body = _canonical(record).decode()
    ambiguous = '{"digest":"ignored",' + body[1:]
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE receipts SET body=?", (ambiguous,))
    with pytest.raises(ValueError, match="duplicate stored JSON key"):
        store.replay()
    with pytest.raises(ValueError, match="duplicate stored JSON key"):
        store.append(record)


_CRASH_APPEND = """
import os
import sys
from apedp_dyn.discovery_l2 import counterfactual_memory as m
path, phase = sys.argv[1:]
store = m.CounterfactualMemory(path)
report = store.replay()[0]["payload"]["report"]
records = [m.make_receipt(dataset_digest=f"{i:064x}", revision="b" * 40,
                          cpu_seconds=0.1, report=report) for i in (1, 2)]
original = m._chain_step
if phase == "before_commit":
    def interrupted(head, index, digest):
        if index == 3:
            os._exit(73)
        return original(head, index, digest)
    m._chain_step = interrupted
store.append_batch(records)
os._exit(74)
"""


@pytest.mark.parametrize("phase,exit_code,expected_count", [
    ("before_commit", 73, 1), ("after_commit", 74, 3),
])
def test_process_crash_append_recovery(tmp_path, phase, exit_code, expected_count):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    first = receipt()
    store.append(first)
    result = subprocess.run(
        [sys.executable, "-c", _CRASH_APPEND, str(store.path), phase],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        timeout=30, check=False,
    )
    assert result.returncode == exit_code, result.stderr
    recovered = CounterfactualMemory(store.path)
    records = recovered.replay()
    assert len(records) == expected_count and records[0] == first
    if expected_count == 3:
        assert [r["payload"]["dataset_digest"] for r in records[1:]] == [f"{i:064x}" for i in (1, 2)]
    assert recovered.stored_checkpoint() == history_checkpoint(records)
    assert recovered.checkpoint() == recovered.stored_checkpoint()


_CRASH_LEGACY = """
import os
import runpy
import sys
from apedp_dyn.discovery_l2 import counterfactual_memory as m
path, phase, authority_path, test_file = sys.argv[1:]
helpers = runpy.run_path(test_file)
authority = helpers["_MigrationAuthorityFixture"](authority_path)
permit = authority.permit()
ctx = helpers["_migration_context"](authority, permit)
if phase == "after_reservation":
    reserve = authority.reserve_migration
    def interrupt(*args, **kwargs):
        assert reserve(*args, **kwargs)
        os._exit(75)
    authority.reserve_migration = interrupt
elif phase == "before_commit":
    validate = m._validate_memory_schema
    def interrupt(db, version, **kwargs):
        validate(db, version, **kwargs)
        if version == 2:
            os._exit(76)
    m._validate_memory_schema = interrupt
elif phase == "after_destination_commit":
    def interrupt(*args, **kwargs):
        os._exit(77)
    authority.confirm_migration = interrupt
elif phase == "after_authority_commit":
    confirm = authority.confirm_migration
    def interrupt(*args, **kwargs):
        assert confirm(*args, **kwargs)
        os._exit(78)
    authority.confirm_migration = interrupt
m.migrate_legacy_memory(path, migration=ctx)
raise AssertionError("fault injection did not exit")
"""


@pytest.mark.parametrize("phase,exit_code,version,state", [
    ("after_reservation", 75, 0, "PREPARED"),
    ("before_commit", 76, 0, "PREPARED"),
    ("after_destination_commit", 77, 2, "PREPARED"),
    ("after_authority_commit", 78, 2, "COMMITTED"),
])
def test_process_crash_legacy_sqlite_recovery(tmp_path, phase, exit_code, version, state):
    path, record, authority, permit = _migration_fixture(tmp_path)
    ctx = _migration_context(authority, permit)
    result = subprocess.run(
        [sys.executable, "-c", _CRASH_LEGACY, str(path), phase,
         str(authority.path), str(Path(__file__).resolve())],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        timeout=30, check=False,
    )
    assert result.returncode == exit_code, result.stderr
    assert authority.status() == state
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == version
        assert db.execute("SELECT digest, body FROM receipts").fetchall() == [
            (record["digest"], _canonical(record).decode()),
        ]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == ({"receipts"} if version == 0 else {"receipts", "chain_state", "migration_marker"})
    if version == 0:
        # Uncertain reserved operations cannot be retried or silently released.
        before = path.read_bytes()
        with pytest.raises(ValueError, match="reservation unavailable or rejected"):
            migrate_legacy_memory(path, migration=ctx)
        assert path.read_bytes() == before
        assert authority.status() == "PREPARED"
    else:
        with pytest.raises(ValueError, match="requires authority confirmation"):
            CounterfactualMemory(path)
        store = CounterfactualMemory(path, migration=ctx)
        assert store.stored_checkpoint() == store.checkpoint() == history_checkpoint([record])
        assert authority.status() == "COMMITTED"


@pytest.mark.parametrize("body", ["x" * 20000, '{"payload":{},"payload":{}}'])
def test_oversized_or_ambiguous_anchor_body_rejected(tmp_path, body):
    memory = CounterfactualMemory(tmp_path / "memory.sqlite")
    anchors = ExternalAnchorStore(tmp_path / "anchors.sqlite", memory)
    key = b"k" * 32
    anchors.initialize(ledger_id="study", key=key)
    previous = anchors.read("study")
    with closing(sqlite3.connect(anchors.path)) as db, db:
        db.execute("UPDATE anchors SET body=?", (body,))
    before = anchors.path.read_bytes()
    with pytest.raises(ValueError):
        anchors.read("study")
    with pytest.raises(ValueError, match="missing or stale"):
        anchors.advance(memory, previous, ledger_id="study", key=key)
    assert anchors.path.read_bytes() == before


@pytest.mark.parametrize("tamper", ["delete_suffix", "rewrite_head", "rewrite_count"])
def test_authenticated_prefix_requires_consistent_complete_chain(tmp_path, tamper):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    first = receipt()
    second = make_receipt(dataset_digest="c" * 64, revision="b" * 40,
                          cpu_seconds=0.2, report=first["payload"]["report"])
    store.append(first)
    prefix = store.checkpoint()
    key = b"k" * 32
    anchor = authenticate_checkpoint(prefix, ledger_id="study", key=key)
    store.append(second)
    assert store.verify_prefix(prefix)
    assert verify_authenticated_prefix(store, anchor, ledger_id="study", key=key)
    with closing(sqlite3.connect(store.path)) as db, db:
        if tamper == "delete_suffix":
            db.execute("DELETE FROM receipts WHERE digest=?", (second["digest"],))
        elif tamper == "rewrite_head":
            db.execute("UPDATE chain_state SET head=?", ("0" * 64,))
        else:
            db.execute("UPDATE chain_state SET count=1")
    before = store.path.read_bytes()
    assert not store.verify_prefix(prefix)
    assert not verify_authenticated_prefix(store, anchor, ledger_id="study", key=key)
    assert store.path.read_bytes() == before


@pytest.mark.parametrize("body", ['{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}', '{"x":1e999}'])
def test_nonfinite_stored_json_rejected(body):
    with pytest.raises(ValueError, match="nonfinite record number"):
        memory_module._decode_record(body)


def test_receipt_structure_checked_before_numeric_report_validation():
    report = receipt()["payload"]["report"]
    report["baseline"] = {"status": "MEASURED", "rank": 1,
                          "residual_rms": 1 << 100000, "condition": 1.0}
    with pytest.raises(ValueError, match="oversized record integer"):
        make_receipt(dataset_digest="a" * 64, revision="b" * 40,
                     cpu_seconds=0.1, report=report)
    with pytest.raises(ValueError, match="oversized record integer"):
        make_receipt(dataset_digest="a" * 64, revision="b" * 40,
                     cpu_seconds=1 << 100000, report=receipt()["payload"]["report"])
    # The 1024-bit structural limit includes integers beyond finite float64.
    with pytest.raises(ValueError, match="finite nonnegative CPU seconds"):
        make_receipt(dataset_digest="a" * 64, revision="b" * 40,
                     cpu_seconds=(1 << 1024) - 1, report=receipt()["payload"]["report"])
    report["baseline"]["residual_rms"] = (1 << 1024) - 1
    with pytest.raises(ValueError, match="invalid development diagnostic schema"):
        make_receipt(dataset_digest="a" * 64, revision="b" * 40,
                     cpu_seconds=0.1, report=report)


@pytest.mark.parametrize("case", ["ordinary", "rank_deficient", "noisy", "extreme", "unresolved"])
def test_actual_diagnostic_producers_roundtrip_receipts(tmp_path, monkeypatch, case):
    import numpy as np

    from apedp_dyn.discovery_l2.counterfactual_conditioning import compare_conditioning
    from apedp_dyn.discovery_l2.counterfactual_representation import compare_representations

    rng = np.random.default_rng(108)
    train = rng.normal(size=(24, 2))
    validation = rng.normal(size=(16, 2)) + 5.0
    target = train[:, 0] + train[:, 1]
    observed = validation[:, 0] + validation[:, 1]
    design = train.copy()
    if case == "rank_deficient":
        design[:, 1] = design[:, 0]
        train[:, 1] = train[:, 0]
        validation[:, 1] = validation[:, 0]
    elif case == "noisy":
        target += rng.normal(0, 0.1, len(train))
        observed += rng.normal(0, 0.1, len(validation))
    elif case == "extreme":
        design *= 1e150
        train *= 1e200
        validation *= 1e200
    elif case == "unresolved":
        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("injected nonconvergence")
        monkeypatch.setattr(np.linalg, "lstsq", fail)

    conditioning = compare_conditioning(design, target)
    representation = compare_representations(
        train, target, validation, observed,
        train_groups=["train"] * len(train), validation_groups=["validation"] * len(validation),
        train_times=np.arange(len(train)),
        validation_times=np.arange(len(train) + 2, len(train) + 2 + len(validation)),
        temporal_gap=1.0,
    )
    assert conditioning["promotion"] is None
    assert representation["promotion"] is None and representation["selected"] is None
    assert not representation["independence_verified"]
    if case == "unresolved":
        assert conditioning["baseline"] == conditioning["alternative"] == {"status": "UNRESOLVED"}
        assert all(r == {"status": "UNRESOLVED"} for r in representation["results"].values())
    if case == "rank_deficient":
        assert conditioning["alternative"]["rank"] == 1
    if case == "extreme":
        assert all(r == {"status": "UNRESOLVED"} for r in representation["results"].values())
    records = [
        make_receipt(dataset_digest=f"{i:064x}", revision="b" * 40,
                     cpu_seconds=0.0, report=report)
        for i, report in enumerate((conditioning, representation))
    ]
    assert all(verify_receipt(r) and not r["payload"]["provenance_verified"] for r in records)
    store = CounterfactualMemory(tmp_path / "producer.sqlite")
    assert store.append_batch(records) == 2
    assert store.replay() == records
    assert store.verify_prefix(history_checkpoint(records))
    assert store.stored_checkpoint() == store.checkpoint() == history_checkpoint(records)


def test_migrated_append_audits_each_prior_receipt_once(tmp_path, monkeypatch):
    path, record, authority, permit = _migration_fixture(tmp_path)
    store = migrate_legacy_memory(path, migration=_migration_context(authority, permit))
    extra = make_receipt(dataset_digest="c" * 64, revision="b" * 40,
                         cpu_seconds=0.1, report=record["payload"]["report"])
    another = make_receipt(dataset_digest="d" * 64, revision="b" * 40,
                           cpu_seconds=0.1, report=record["payload"]["report"])
    seen = []
    verify = memory_module.verify_receipt

    def counted(item):
        seen.append(item["digest"])
        return verify(item)

    with monkeypatch.context() as patch:
        patch.setattr(memory_module, "verify_receipt", counted)
        assert store.append_batch([extra, another]) == 2
    assert sorted(seen) == sorted([record["digest"], extra["digest"], another["digest"]])
    assert store.stored_checkpoint() == history_checkpoint([record, extra, another])
    # The audited state is transaction-local. A subsequent tamper cannot reuse it.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM receipts WHERE digest=?", (record["digest"],))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="does not extend permit checkpoint"):
        store.append(record)
    assert path.read_bytes() == before


@pytest.mark.parametrize("ddl", [
    "CREATE INDEX extra ON receipts(body)",
    "CREATE TRIGGER extra BEFORE INSERT ON receipts BEGIN SELECT RAISE(IGNORE); END",
    "ALTER TABLE receipts RENAME TO original",
    "PRAGMA user_version=9",
])
def test_quarantine_rejects_unknown_database_schema(tmp_path, ddl):
    path = tmp_path / "legacy.sqlite"
    _legacy_file(path, receipt())
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(ddl)
    before = path.read_bytes()
    with pytest.raises(memory_module.QuarantineInventoryError, match="unsupported quarantine"):
        list(inspect_legacy_receipts(path))
    assert path.read_bytes() == before


def test_quarantine_reports_database_level_read_failure(tmp_path):
    path = tmp_path / "corrupt.sqlite"
    before = b"not a SQLite database" * 100
    path.write_bytes(before)
    with pytest.raises(memory_module.QuarantineInventoryError, match="inventory incomplete"):
        list(inspect_legacy_receipts(path))
    assert path.read_bytes() == before


def test_quarantine_bounds_oversized_digest(tmp_path):
    path = tmp_path / "legacy.sqlite"
    record = receipt()
    _legacy_file(path, record)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE receipts SET digest=?", ("x" * (1 << 20),))
        assert db.execute(memory_module._RECEIPT_SCAN).fetchone()[0] is None
    before = path.read_bytes()
    inventory = list(inspect_legacy_receipts(path))
    assert len(inventory) == 1
    assert inventory[0]["status"] == "CORRUPT_OR_UNREADABLE"
    assert path.read_bytes() == before


def test_quarantine_can_inventory_rows_despite_invalid_chain_state(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    store.append(receipt())
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE chain_state SET head=?", ("x" * (1 << 20),))
    before = store.path.read_bytes()
    rows = list(inspect_legacy_receipts(store.path))
    assert rows[0]["status"] == "CURRENT_SCHEMA_VALID" and not rows[0]["provenance_verified"]
    with pytest.raises(ValueError, match="invalid chain state"):
        store.replay()
    assert store.path.read_bytes() == before


def test_operational_scan_rejects_oversized_digest(tmp_path):
    store = CounterfactualMemory(tmp_path / "memory.sqlite")
    store.append(receipt())
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE receipts SET digest=?", ("x" * (1 << 20),))
    before = store.path.read_bytes()
    with pytest.raises(ValueError, match="invalid stored receipt"):
        store.append(receipt())
    assert not store.verify_prefix(history_checkpoint([]))
    assert store.path.read_bytes() == before


def test_historical_serializers_golden_receipt_corpus():
    import random

    # Generated by the Git-blob-verified 5126fdc and c1d8798 serializers
    # on synthetic valid reports; not a claim about retained archives.
    rng = random.Random(108)
    records = []
    for i in range(128):
        if i < 64:
            report = {
                "schema": "apedp.conditioning-diagnostic/v1", "scope": "DEVELOPMENT_IN_SAMPLE",
                "rows": 12, "columns": 2, "causal_claim": None, "promotion": None,
                "baseline": {"status": "UNRESOLVED"} if i % 3 == 0 else {
                    "status": "MEASURED", "rank": i % 3, "residual_rms": rng.random(), "condition": None,
                },
                "alternative": {"status": "MEASURED", "rank": i % 3,
                                "residual_rms": rng.random(), "condition": 1 + rng.random()},
            }
        else:
            report = {
                "schema": "apedp.representation-diagnostic/v1",
                "scope": "CALLER_SUPPLIED_DEVELOPMENT_PARTITIONS", "train_rows": 12,
                "validation_rows": 8, "basis_width": 4, "partition_check": "EXACT_INPUT_DISJOINT",
                "near_duplicate_atol": 0.0, "group_disjoint_checked": bool(i % 2),
                "temporal_disjoint_checked": bool(i % 2), "temporal_gap": float(i % 2),
                "independence_verified": False, "selected": None, "promotion": None,
                "results": {kind: {"status": "UNRESOLVED"} if i % 5 == 0 else {
                    "status": "MEASURED", "rank": i % 5, "train_rms": rng.random(),
                    "validation_rms": rng.random(),
                } for kind in ("ADDITIVE_SQUARE", "PRODUCT", "SUM_SQUARE")},
            }
        records.append(make_receipt(
            dataset_digest=f"{i:064x}", revision="b" * 40, report=report,
            cpu_seconds=(0.0, -0.0, 1e-300, 1e100)[i % 4],
        ))
    assert all(verify_receipt(record) for record in records)
    assert hashlib.sha256(b"\n".join(_canonical(r) for r in records)).hexdigest() == (
        "c867f046532f0dc0e9a0d67ebedb4961523b736999c533dc743529baf1bff63c"
    )


def test_reservation_and_confirmation_hold_no_destination_lock(tmp_path, monkeypatch):
    path, record, authority, permit = _migration_fixture(tmp_path)
    observed = []
    reserve = authority.reserve_migration
    confirm = authority.confirm_migration

    def check_no_lock(callback, *args, **kwargs):
        with closing(sqlite3.connect(path, timeout=0)) as db, db:
            db.execute("BEGIN EXCLUSIVE")
            observed.append(db.execute("PRAGMA user_version").fetchone()[0])
        return callback(*args, **kwargs)

    monkeypatch.setattr(authority, "reserve_migration", lambda *a, **k: check_no_lock(reserve, *a, **k))
    monkeypatch.setattr(authority, "confirm_migration", lambda *a, **k: check_no_lock(confirm, *a, **k))
    store = migrate_legacy_memory(path, migration=_migration_context(authority, permit))
    assert observed == [0, 2]
    assert store.replay() == [record]
    assert authority.status() == "COMMITTED"


@pytest.mark.parametrize("change, message", [
    ("history", "checkpoint mismatch"),
    ("schema", "unexpected memory schema"),
    ("replace", "destination identity changed"),
    ("remove", "destination unavailable"),
])
def test_migration_revalidates_destination_after_reservation(tmp_path, monkeypatch, change, message):
    path, record, authority, permit = _migration_fixture(tmp_path)
    reserve = authority.reserve_migration
    ctx = _migration_context(authority, permit)
    after_change = []

    def change_destination(*args, **kwargs):
        assert reserve(*args, **kwargs)
        if change == "history":
            other = make_receipt(dataset_digest="c" * 64, revision="b" * 40,
                                 cpu_seconds=0.1, report=record["payload"]["report"])
            with closing(sqlite3.connect(path, timeout=0)) as db, db:
                db.execute("INSERT INTO receipts VALUES (?, ?)", (other["digest"], _canonical(other).decode()))
        elif change == "schema":
            with closing(sqlite3.connect(path, timeout=0)) as db, db:
                db.execute("CREATE TABLE unexpected (body TEXT)")
        elif change == "replace":
            replacement = tmp_path / "replacement.sqlite"
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
        else:
            path.unlink()
        after_change.append(path.read_bytes() if path.exists() else None)
        return True

    monkeypatch.setattr(authority, "reserve_migration", change_destination)
    with pytest.raises(ValueError, match=message):
        migrate_legacy_memory(path, migration=ctx)
    assert authority.status() == "PREPARED"
    assert (path.read_bytes() if path.exists() else None) == after_change[0]
    if path.exists():
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 0
            assert db.execute("SELECT name FROM sqlite_master WHERE name='migration_marker'").fetchone() is None


def test_migrated_prefix_and_anchor_use_one_full_scan(tmp_path, monkeypatch):
    path, record, authority, permit = _migration_fixture(tmp_path)
    store = migrate_legacy_memory(path, migration=_migration_context(authority, permit))
    records = [record] + [make_receipt(dataset_digest=f"{i:064x}", revision="b" * 40,
                                      cpu_seconds=0.1, report=record["payload"]["report"])
                          for i in range(1, 9)]
    store.append_batch(records[1:])
    prefix = history_checkpoint(records[:4])
    final = history_checkpoint(records)
    anchor = authenticate_checkpoint(prefix, ledger_id="study", key=b"k" * 32)
    verified = []
    original = memory_module.verify_receipt

    def counted(item):
        verified.append(item["digest"])
        return original(item)

    monkeypatch.setattr(memory_module, "verify_receipt", counted)
    assert store.verify_prefix(prefix)
    assert verified == [r["digest"] for r in records]
    verified.clear()
    updated = advance_authenticated_anchor(store, anchor, ledger_id="study", key=b"k" * 32)
    assert updated["payload"]["checkpoint"] == final
    assert verified == [r["digest"] for r in records]


@pytest.mark.parametrize("tamper", ["migration_prefix", "suffix", "count", "head", "requested_prefix", "future_prefix"])
def test_combined_prefix_audit_rejects_all_invalid_requirements(tmp_path, tamper):
    path, record, authority, permit = _migration_fixture(tmp_path)
    store = migrate_legacy_memory(path, migration=_migration_context(authority, permit))
    extra = make_receipt(dataset_digest="c" * 64, revision="b" * 40,
                         cpu_seconds=0.1, report=record["payload"]["report"])
    store.append(extra)
    prefix = history_checkpoint([record])
    with closing(sqlite3.connect(path)) as db, db:
        if tamper == "migration_prefix":
            other = make_receipt(dataset_digest="d" * 64, revision="b" * 40,
                                 cpu_seconds=0.1, report=record["payload"]["report"])
            db.execute("UPDATE receipts SET digest=?, body=? WHERE digest=?",
                       (other["digest"], _canonical(other).decode(), record["digest"]))
            prefix = history_checkpoint([other, extra])
            db.execute("UPDATE chain_state SET head=?", (prefix["head"],))
        elif tamper == "suffix":
            db.execute("UPDATE receipts SET body='{}' WHERE digest=?", (extra["digest"],))
        elif tamper == "count":
            db.execute("UPDATE chain_state SET count=1")
        elif tamper == "head":
            db.execute("UPDATE chain_state SET head=?", ("0" * 64,))
        elif tamper == "requested_prefix":
            prefix["head"] = "0" * 64
        else:
            prefix["count"] = 3
    before = path.read_bytes()
    anchor = authenticate_checkpoint(prefix, ledger_id="study", key=b"k" * 32)
    assert not store.verify_prefix(prefix)
    with pytest.raises(ValueError):
        advance_authenticated_anchor(store, anchor, ledger_id="study", key=b"k" * 32)
    assert path.read_bytes() == before


@pytest.mark.parametrize("keyed", [False, True])
@pytest.mark.parametrize("ack", [False, None, 1, "accepted", {"accepted": True}])
def test_publication_requires_exact_authority_acknowledgement(tmp_path, keyed, ack):
    store = CounterfactualMemory(tmp_path / "receipts.sqlite")
    store.append(receipt())
    key = b"k" * 32
    keyring = AnchorKeyring({"k": key}, active="k")
    empty = history_checkpoint([])
    previous = (keyring.sign(empty, ledger_id="study") if keyed else
                authenticate_checkpoint(empty, ledger_id="study", key=key))

    class Authority:
        def read(self, ledger_id):
            return previous

        def compare_and_swap(self, ledger_id, expected, updated):
            return ack

    with pytest.raises(ValueError, match="authority rejected"):
        if keyed:
            publish_keyed_anchor(store, Authority(), ledger_id="study", keyring=keyring)
        else:
            publish_trusted_anchor(store, Authority(), ledger_id="study", key=key)


@pytest.mark.parametrize("keyed", [False, True])
def test_publication_detaches_authority_arguments(tmp_path, keyed):
    store = CounterfactualMemory(tmp_path / "receipts.sqlite")
    store.append(receipt())
    key = b"k" * 32
    keyring = AnchorKeyring({"k": key}, active="k")
    empty = history_checkpoint([])
    previous = (keyring.sign(empty, ledger_id="study") if keyed else
                authenticate_checkpoint(empty, ledger_id="study", key=key))
    before = _canonical(previous)
    final = store.checkpoint()
    signed = (keyring.sign(final, ledger_id="study") if keyed else
              authenticate_checkpoint(final, ledger_id="study", key=key))

    class Authority:
        def read(self, ledger_id):
            return previous

        def compare_and_swap(self, ledger_id, expected, updated):
            assert _canonical(expected) == before
            assert updated == signed
            expected.clear()
            updated.clear()
            return True

    if keyed:
        result = publish_keyed_anchor(store, Authority(), ledger_id="study", keyring=keyring)
    else:
        result = publish_trusted_anchor(store, Authority(), ledger_id="study", key=key)
    assert result == signed
    assert _canonical(previous) == before


@pytest.mark.parametrize("change, message", [
    ("history", "invalid|checkpoint"),
    ("marker", "marker"),
    ("schema", "schema"),
    ("replace", "destination identity changed"),
    ("remove", "destination unavailable"),
])
def test_migration_revalidates_destination_after_confirmation(tmp_path, monkeypatch, change, message):
    path, _record, authority, permit = _migration_fixture(tmp_path)
    ctx = _migration_context(authority, permit)
    confirm = authority.confirm_migration
    after_change = []

    def change_destination(*args, **kwargs):
        assert confirm(*args, **kwargs)
        if change in ("history", "marker", "schema"):
            with closing(sqlite3.connect(path, timeout=0)) as db, db:
                if change == "history":
                    db.execute("UPDATE receipts SET body='{}'")
                elif change == "marker":
                    db.execute("UPDATE migration_marker SET operation_id=?", ("b" * 32,))
                else:
                    db.execute("CREATE TABLE unexpected (body TEXT)")
        elif change == "replace":
            replacement = tmp_path / "replacement.sqlite"
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
        else:
            path.unlink()
        after_change.append(path.read_bytes() if path.exists() else None)
        return True

    monkeypatch.setattr(authority, "confirm_migration", change_destination)
    with pytest.raises(ValueError, match=message):
        migrate_legacy_memory(path, migration=ctx)
    assert authority.status() == "COMMITTED"
    assert after_change == [path.read_bytes() if path.exists() else None]


def test_confirmation_revalidation_accepts_valid_concurrent_append(tmp_path, monkeypatch):
    path, record, authority, permit = _migration_fixture(tmp_path)
    ctx = _migration_context(authority, permit)
    store = migrate_legacy_memory(path, migration=ctx)
    extra = make_receipt(dataset_digest="c" * 64, revision="b" * 40,
                         cpu_seconds=0.1, report=record["payload"]["report"])
    confirm = authority.confirm_migration

    def confirm_and_append(*args, **kwargs):
        assert confirm(*args, **kwargs)
        assert store.append(extra)
        return True

    monkeypatch.setattr(authority, "confirm_migration", confirm_and_append)
    reopened = CounterfactualMemory(path, migration=ctx)
    assert reopened.replay() == [record, extra]
    assert reopened.verify_prefix(history_checkpoint([record]))


@pytest.mark.parametrize("keyed", [False, True])
@pytest.mark.parametrize("committed", [False, True])
def test_read_only_anchor_observation_after_lost_ack(tmp_path, keyed, committed):
    store = CounterfactualMemory(tmp_path / "receipts.sqlite")
    store.append(receipt())
    key = b"k" * 32
    keyring = AnchorKeyring({"k": key}, active="k")
    previous = (keyring.sign(history_checkpoint([]), ledger_id="study") if keyed else
                authenticate_checkpoint(history_checkpoint([]), ledger_id="study", key=key))
    policy = {"keyring": keyring} if keyed else {"key": key}
    attempted = (keyring.advance(store, previous, ledger_id="study") if keyed else
                 advance_authenticated_anchor(store, previous, ledger_id="study", key=key))
    path = tmp_path / "authority.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE anchor (body TEXT NOT NULL)")
        db.execute("INSERT INTO anchor VALUES (?)", (_canonical(previous).decode(),))

    class Authority:
        calls = 0

        def read(self, ledger_id):
            with closing(sqlite3.connect(path)) as db:
                return json.loads(db.execute("SELECT body FROM anchor").fetchone()[0])

        def compare_and_swap(self, ledger_id, expected, updated):
            self.calls += 1
            assert expected == previous and updated == attempted
            if committed:
                with closing(sqlite3.connect(path)) as db, db:
                    assert db.execute("UPDATE anchor SET body=? WHERE body=?", (
                        _canonical(updated).decode(), _canonical(expected).decode(),
                    )).rowcount == 1
            raise TimeoutError("lost acknowledgement")

    authority = Authority()
    with pytest.raises(TimeoutError):
        if keyed:
            publish_keyed_anchor(store, authority, ledger_id="study", keyring=keyring)
        else:
            publish_trusted_anchor(store, authority, ledger_id="study", key=key)
    before = (path.read_bytes(), store.path.read_bytes())
    result = memory_module.inspect_anchor_publication(store, authority, attempted, ledger_id="study", **policy)
    assert result == ("EXACT_ENVELOPE_OBSERVED" if committed else "EARLIER_CHECKPOINT_OBSERVED")
    assert authority.calls == 1
    assert before == (path.read_bytes(), store.path.read_bytes())


@pytest.mark.parametrize("case", ["rotation", "extension", "bad_mac", "wrong_ledger", "revoked", "future", "corrupt_suffix", "conflict"])
def test_keyed_anchor_observation_requires_authenticated_history(tmp_path, case):
    store = CounterfactualMemory(tmp_path / "receipts.sqlite")
    first = receipt()
    extra = make_receipt(dataset_digest="c" * 64, revision="b" * 40,
                         cpu_seconds=0.1, report=first["payload"]["report"])
    store.append_batch([first, extra])
    keys = {"old": b"o" * 32, "new": b"n" * 32}
    old = AnchorKeyring(keys, active="old")
    current = AnchorKeyring(keys, active="new")
    attempted = old.sign(history_checkpoint([first]), ledger_id="study")
    observed = current.sign(history_checkpoint([first, extra]), ledger_id="study")
    if case == "rotation":
        observed = current.sign(history_checkpoint([first]), ledger_id="study")
    elif case == "bad_mac":
        observed["mac"] = "0" * 64
    elif case == "wrong_ledger":
        observed = current.sign(history_checkpoint([first, extra]), ledger_id="other")
    elif case == "revoked":
        current = AnchorKeyring(keys, active="new", revoked=frozenset({"old"}))
    elif case == "future":
        future = history_checkpoint([first, extra])
        future["count"] += 1
        observed = current.sign(future, ledger_id="study")
    elif case == "corrupt_suffix":
        observed = current.sign(history_checkpoint([first]), ledger_id="study")
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("UPDATE receipts SET body='{}' WHERE digest=?", (extra["digest"],))
    elif case == "conflict":
        conflicting = history_checkpoint([extra])
        observed = current.sign(conflicting, ledger_id="study")

    class Authority:
        def read(self, ledger_id):
            return observed

        def compare_and_swap(self, *args):
            pytest.fail("observation must never perform CAS")

    before = store.path.read_bytes()
    if case in ("rotation", "extension"):
        result = memory_module.inspect_anchor_publication(store, Authority(), attempted,
                                                          ledger_id="study", keyring=current)
        assert result == ("SAME_CHECKPOINT_OBSERVED" if case == "rotation" else "LATER_CHECKPOINT_OBSERVED")
    else:
        with pytest.raises(ValueError):
            memory_module.inspect_anchor_publication(store, Authority(), attempted,
                                                      ledger_id="study", keyring=current)
    assert store.path.read_bytes() == before


@pytest.mark.parametrize("both", [False, True])
def test_anchor_observation_requires_one_policy_before_read(tmp_path, both):
    store = CounterfactualMemory(tmp_path / "receipts.sqlite")
    key = b"k" * 32
    keyring = AnchorKeyring({"k": key}, active="k")

    class Authority:
        def read(self, ledger_id):
            pytest.fail("invalid policy must not call authority")

    policy = {"key": key, "keyring": keyring} if both else {}
    with pytest.raises(ValueError, match="exactly one"):
        memory_module.inspect_anchor_publication(store, Authority(), {}, ledger_id="study", **policy)


def test_anchor_observation_preserves_mandatory_migration_prefix(tmp_path):
    path, record, authority, permit = _migration_fixture(tmp_path)
    store = migrate_legacy_memory(path, migration=_migration_context(authority, permit))
    other = make_receipt(dataset_digest="d" * 64, revision="b" * 40,
                         cpu_seconds=0.1, report=record["payload"]["report"])
    checkpoint = history_checkpoint([other])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE receipts SET digest=?, body=?", (other["digest"], _canonical(other).decode()))
        db.execute("UPDATE chain_state SET head=?", (checkpoint["head"],))
    signed = authenticate_checkpoint(checkpoint, ledger_id="study", key=b"k" * 32)

    class Authority:
        def read(self, ledger_id):
            return signed

    before = path.read_bytes()
    with pytest.raises(ValueError, match="disagrees"):
        memory_module.inspect_anchor_publication(store, Authority(), signed,
                                                  ledger_id="study", key=b"k" * 32)
    assert path.read_bytes() == before
