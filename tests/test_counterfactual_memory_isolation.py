import json
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from apedp_dyn.discovery_l2 import counterfactual_memory_isolation as isolation
from apedp_dyn.discovery_l2.counterfactual_memory import _canonical, make_receipt


def _record():
    return make_receipt(dataset_digest="a" * 64, revision="b" * 40, cpu_seconds=0.1,
                        report={"schema": "apedp.conditioning-diagnostic/v1",
                                "scope": "DEVELOPMENT_IN_SAMPLE", "promotion": None,
                                "rows": 4, "columns": 2, "causal_claim": None,
                                "baseline": {"status": "UNRESOLVED"},
                                "alternative": {"status": "UNRESOLVED"}})


def _snapshot(path, records):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE receipts (digest TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.executemany("INSERT INTO receipts VALUES (?, ?)", records)
    return path.read_bytes()


linux = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only resource isolation")


@linux
def test_isolated_valid_receipt():
    assert isolation.validate_receipt_bytes(_canonical(_record())) is None


@linux
@pytest.mark.parametrize("body", [b"\xff", b"{}", b'{"x":1e999}', b'{"x":0,"x":1}',
                                   b'{"x":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}",
                                   b'{"x":[' + b"0," * 5000 + b"0]}", b" " * 16385])
def test_isolated_hostile_receipts(body):
    with pytest.raises(isolation.IsolatedValidationError):
        isolation.validate_receipt_bytes(body)


@linux
def test_isolated_inventory_preserves_original(tmp_path):
    path = tmp_path / "snapshot.sqlite"
    record = _record()
    snapshot = _snapshot(path, [(record["digest"], _canonical(record).decode()),
                                ("f" * 64, "x" * 100_000), ("e" * 64, "{}")])
    assert isolation.inventory_snapshot(snapshot) == {"CURRENT_SCHEMA_VALID": 1, "CORRUPT_OR_UNREADABLE": 2}
    assert path.read_bytes() == snapshot
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


@linux
def test_isolated_inventory_empty(tmp_path):
    assert isolation.inventory_snapshot(_snapshot(tmp_path / "empty.sqlite", [])) == {}


@linux
def test_isolated_inventory_rejects_partial_result(tmp_path):
    snapshot = _snapshot(tmp_path / "many.sqlite", [(f"{i:064x}", "{}") for i in range(513)])
    with pytest.raises(isolation.IsolatedValidationError):
        isolation.inventory_snapshot(snapshot)


@linux
def test_isolated_inventory_wrong_schema(tmp_path):
    path = tmp_path / "wrong.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE receipts (digest TEXT, body TEXT)")
    with pytest.raises(isolation.IsolatedValidationError):
        isolation.inventory_snapshot(path.read_bytes())


@pytest.mark.parametrize("data", [b"", bytearray(b"{}"), b"x" * (isolation.MAX_SNAPSHOT_BYTES + 1), b"not sqlite"])
def test_input_rejected_before_launch(data, monkeypatch):
    def never(*args, **kwargs):
        pytest.fail("must reject before worker launch")

    monkeypatch.setattr(isolation.subprocess, "run", never)
    with pytest.raises(isolation.IsolatedValidationError):
        isolation.inventory_snapshot(data)


def test_wal_header_rejected_before_launch(tmp_path, monkeypatch):
    snapshot = bytearray(_snapshot(tmp_path / "wal.sqlite", []))
    snapshot[18:20] = b"\x02\x02"
    monkeypatch.setattr(isolation.subprocess, "run", lambda *a, **k: pytest.fail("unexpected launch"))
    with pytest.raises(isolation.IsolatedValidationError, match="offline"):
        isolation.inventory_snapshot(bytes(snapshot))


@linux
@pytest.mark.parametrize("outcome", ["timeout", "signal", "stderr", "oversized", "malformed", "partial", "bad_count", "excess_count", "bad_status", "duplicate_keys", "large_error"])
def test_worker_failures_never_return_inventory(tmp_path, monkeypatch, outcome):
    snapshot = _snapshot(tmp_path / "db.sqlite", [])

    def fail(*args, **kwargs):
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(args[0], 3)
        rc, stdout, stderr = 0, b'{"counts":{}}', b""
        if outcome == "signal":
            rc = -9
        elif outcome == "stderr":
            stderr = b"worker error"
        elif outcome == "oversized":
            stdout = b"x" * 4097
        elif outcome == "malformed":
            stdout = b"{"
        elif outcome == "partial":
            stdout = json.dumps({"counts": {"CURRENT_SCHEMA_VALID": 1}, "partial": True}).encode()
        elif outcome == "bad_count":
            stdout = b'{"counts":{"CURRENT_SCHEMA_VALID":true}}'
        elif outcome == "excess_count":
            stdout = b'{"counts":{"CURRENT_SCHEMA_VALID":513}}'
        elif outcome == "bad_status":
            stdout = b'{"counts":{"AUTHENTICATED":1}}'
        elif outcome == "duplicate_keys":
            stdout = b'{"counts":{},"counts":{}}'
        elif outcome == "large_error":
            stderr = b"x" * (1024 * 1024)
        kwargs["stdout"].write(stdout)
        kwargs["stderr"].write(stderr)
        return subprocess.CompletedProcess(args[0], rc)

    monkeypatch.setattr(isolation.subprocess, "run", fail)
    with pytest.raises(isolation.IsolatedValidationError):
        isolation.inventory_snapshot(snapshot)


def test_unsupported_platform_fails_closed(monkeypatch):
    monkeypatch.setattr(isolation.sys, "platform", "win32")
    monkeypatch.setattr(isolation.subprocess, "run", lambda *a, **k: pytest.fail("unexpected launch"))
    with pytest.raises(isolation.IsolatedValidationError, match="Linux"):
        isolation.validate_receipt_bytes(_canonical(_record()))


def test_receipt_response_requires_exact_boolean(monkeypatch):
    monkeypatch.setattr(isolation, "_execute", lambda *a: {"valid": 1})
    with pytest.raises(isolation.IsolatedValidationError):
        isolation.validate_receipt_bytes(_canonical(_record()))


@linux
def test_exact_inventory_row_limit_allowed(tmp_path):
    snapshot = _snapshot(tmp_path / "max.sqlite", [(f"{i:064x}", "{}") for i in range(512)])
    assert isolation.inventory_snapshot(snapshot) == {"CORRUPT_OR_UNREADABLE": 512}


@linux
def test_real_worker_sets_limits_before_reading_input():
    probe = """
import resource
import runpy
import sys
worker = runpy.run_path(sys.argv[1])['_worker']
class VerifiedLimits(Exception):
    pass
class Input:
    buffer = None
    def read(self, size):
        assert size == 16385
        assert resource.getrlimit(resource.RLIMIT_AS) == (128*1024*1024,)*2
        assert resource.getrlimit(resource.RLIMIT_CPU) == (1, 2)
        assert resource.getrlimit(resource.RLIMIT_FSIZE) == (8*1024*1024,)*2
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (32, 32)
        assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)
        try:
            bytearray(256*1024*1024)
        except MemoryError:
            raise VerifiedLimits
        raise AssertionError('allocation limit not enforced')
source = Input()
source.buffer = source
sys.stdin = source
try:
    worker('receipt')
except VerifiedLimits:
    print('LIMITS_ENFORCED')
else:
    raise AssertionError('worker did not check limits')
"""
    result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", probe, isolation.__file__],
                            capture_output=True, timeout=5, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == b"LIMITS_ENFORCED\n"
