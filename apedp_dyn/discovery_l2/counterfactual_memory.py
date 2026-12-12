"""Experimental development-only diagnostic receipts; not a referee ledger."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def make_receipt(*, dataset_digest: str, revision: str,
                 report: dict[str, Any], cpu_seconds: float) -> dict[str, Any]:
    """Bind caller-supplied provenance to a diagnostic result, not a verdict."""
    if not re.fullmatch(r"[0-9a-f]{64}", dataset_digest):
        raise ValueError("expected SHA-256 dataset digest")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected Git revision")
    if not 0 <= cpu_seconds < float("inf"):
        raise ValueError("expected finite nonnegative CPU seconds")
    scopes = {
        "apedp.conditioning-diagnostic/v1": "DEVELOPMENT_IN_SAMPLE",
        "apedp.representation-diagnostic/v1": "CALLER_SUPPLIED_DEVELOPMENT_PARTITIONS",
    }
    if report.get("schema") not in scopes or report.get("scope") != scopes[report["schema"]]:
        raise ValueError("expected development diagnostic")
    if report.get("promotion") is not None or report.get("selected") is not None:
        raise ValueError("diagnostic cannot promote or select")
    payload = {
        "schema": "apedp.counterfactual-receipt/v1",
        "dataset_digest": dataset_digest,
        "revision": revision,
        "cpu_seconds": float(cpu_seconds),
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
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
