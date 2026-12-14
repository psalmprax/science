import hashlib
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
    _canonical,
    advance_authenticated_anchor,
    authenticate_checkpoint,
    history_checkpoint,
    inspect_legacy_receipts,
    make_receipt,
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


def test_legacy_migration_requires_matching_checkpoint(tmp_path):
    path = tmp_path / "legacy.sqlite"
    record = receipt()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE receipts (digest TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("INSERT INTO receipts VALUES (?, ?)",
                   (record["digest"], _canonical(record).decode()))
    before = path.read_bytes()
    keyring = AnchorKeyring({"k": b"k" * 32}, active="k")

    class Authority:
        current = keyring.sign(history_checkpoint([]), ledger_id="study")

        def read(self, ledger_id):
            return self.current

        def compare_and_swap(self, ledger_id, expected, updated):
            return False

    authority = Authority()
    kwargs = {"legacy_authority": authority, "legacy_keyring": keyring,
              "ledger_id": "study"}
    with pytest.raises(ValueError, match="requires authenticated authority"):
        CounterfactualMemory(path)
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        CounterfactualMemory(path, **kwargs)
    expected = history_checkpoint([record])
    authority.current = keyring.sign(expected, ledger_id="other")
    with pytest.raises(ValueError):
        CounterfactualMemory(path, **kwargs)
    authority.current = keyring.sign(expected, ledger_id="study")
    authority.current["mac"] = "0" * 64
    with pytest.raises(ValueError):
        CounterfactualMemory(path, **kwargs)
    assert path.read_bytes() == before
    authority.current = keyring.sign(expected, ledger_id="study")
    store = CounterfactualMemory(path, **kwargs)
    assert store.stored_checkpoint() == expected
    assert store.replay() == [record]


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
import sys
from apedp_dyn.discovery_l2 import counterfactual_memory as m
path, phase = sys.argv[1:]
from contextlib import closing
import sqlite3
with closing(sqlite3.connect(path)) as db:
    record = m._decode_record(db.execute("SELECT body FROM receipts").fetchone()[0])
keyring = m.AnchorKeyring({"k": b"k" * 32}, active="k")
checkpoint = m.history_checkpoint([record])
class Authority:
    def read(self, ledger_id):
        return keyring.sign(checkpoint, ledger_id=ledger_id)
    def compare_and_swap(self, ledger_id, expected, updated):
        return False
if phase == "before_commit":
    def interrupted(head, index, digest):
        os._exit(75)
    m._chain_step = interrupted
m.CounterfactualMemory(path, legacy_authority=Authority(), legacy_keyring=keyring, ledger_id="study")
os._exit(76)
"""


@pytest.mark.parametrize("phase,exit_code,version", [
    ("before_commit", 75, 0), ("after_commit", 76, 1),
])
def test_process_crash_legacy_sqlite_recovery(tmp_path, phase, exit_code, version):
    path = tmp_path / "legacy.sqlite"
    record = receipt()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE receipts (digest TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("INSERT INTO receipts VALUES (?, ?)", (record["digest"], _canonical(record).decode()))
    result = subprocess.run(
        [sys.executable, "-c", _CRASH_LEGACY, str(path), phase],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        timeout=30, check=False,
    )
    assert result.returncode == exit_code, result.stderr
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == version
        assert db.execute("SELECT digest, body FROM receipts").fetchall() == [
            (record["digest"], _canonical(record).decode()),
        ]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == ({"receipts"} if version == 0 else {"receipts", "chain_state"})
    if version == 1:
        store = CounterfactualMemory(path)
        assert store.stored_checkpoint() == store.checkpoint() == history_checkpoint([record])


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
