import sqlite3
from contextlib import closing

import pytest

from apedp_dyn.discovery_l2.counterfactual_memory import CounterfactualMemory, make_receipt, verify_receipt


def receipt():
    return make_receipt(dataset_digest="a"*64, revision="b"*40, cpu_seconds=0.1,
                        report={"schema": "apedp.conditioning-diagnostic/v1",
                                "scope": "DEVELOPMENT_IN_SAMPLE", "promotion": None})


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
