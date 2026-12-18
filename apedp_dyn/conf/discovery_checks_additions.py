"""Thresholds of the discovery benchmarks named since the first file of them was frozen.

Status: experimental

``specifications/discovery_checks_v1.json`` and the module that pins it
(``apedp_dyn/conf/discovery_checks.py``) are two of the files that
PREREG-MMLM-ORDER-2026-11 holds byte for byte since 2026-11-27, so neither can
take a new entry. A threshold named after that date is in
``specifications/discovery_checks_additions_v1.json``, pinned here the same
way. The six older thresholds are imported from the older module as before;
nothing of them is repeated here.

Three thresholds, added on 2026-11-29 by the owner's decision
(``docs/OWNER_DECISIONS_2026-11-29.md``). They say how far beyond its table a
reported law is tried when it is not the true law's own form:

* ``WIDER_ROWS_WIDEN``: each side of every input's range moves out by this
  share of the range's width (0.5: a range twice as wide);
* ``WIDER_ROWS_CAP``: wider rows on which the true law is more than this many
  times its largest size on the table's own range are left out;
* ``WIDER_ROWS_MIN``: with fewer usable wider rows a law is not judged there.

The line it must meet on those rows is the accuracy line that already defines a
wrong law, ``DISCOVERY_ACCURACY_R2``. ``apedp_dyn/discovery_l2/wider_rows.py``
is the one place that applies them. The three values are those of the audit of
2026-11-21 (``scripts/check_recoveries_out_of_range.py``, audit M-23), which had
no criterion attached; ``tests/test_discovery_checks_additions.py`` checks that
they still agree.

For plans frozen from 2026-11-29. Recorded results keep the verdicts their own
plans fixed.

This module checks the file's SHA-256 on import. A changed file fails loudly.

**Not under the trustees' seal.** The request to the trustees
(``docs/GOVERNANCE_RESIGNING_REQUEST.md``, section 8) asks for one signature
over the canonical specification and ``discovery_checks_v1.json``. This file is
not in it, and adding it would change the message they are asked to sign.
Until a later signing lists it, the pin below is only as good as the
repository it lives in. ``manifest_status`` says whether the governance
manifest lists this file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SPEC_PATH = Path(__file__).resolve().parents[2] / "specifications" / "discovery_checks_additions_v1.json"
MANIFEST_PATH = SPEC_PATH.parent / "governance_manifest.json"
SPEC_ID = "discovery_checks_additions_v1"
# 2026-11-29: three WIDER_ROWS thresholds, owner's decision (CHANGELOG.md)
PINNED_SHA256 = "d6df5247fbc415bd9e30ad694b70e4c798dab63bde00cde604740da237bc7a50"


def manifest_status() -> dict[str, Any]:
    """Whether the governance manifest lists this file, and with which digest."""
    sealed: str | None = None
    try:
        payload = json.loads(MANIFEST_PATH.read_bytes().decode("utf-8"))
        entries = payload.get("also_sealed") if isinstance(payload, dict) else None
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and entry.get("file") == SPEC_PATH.name and isinstance(entry.get("sha256"), str):
                sealed = entry["sha256"]
    except (OSError, ValueError):
        sealed = None
    return {"manifest_path": str(MANIFEST_PATH), "listed": sealed is not None, "sealed_sha256": sealed,
            "disk_sha256": PINNED_SHA256, "drift": sealed is not None and sealed != PINNED_SHA256}


MANIFEST_STATUS: dict[str, Any] = manifest_status()
SIGNED_BY_TRUSTEES: bool = bool(MANIFEST_STATUS["listed"] and not MANIFEST_STATUS["drift"])


class DiscoveryChecksAdditionsIntegrityError(RuntimeError):
    """The file of added thresholds is not the one pinned here."""


def load() -> dict[str, Any]:
    """The file's contents, after its hash is checked."""
    content = SPEC_PATH.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != PINNED_SHA256:
        raise DiscoveryChecksAdditionsIntegrityError(
            f"{SPEC_PATH.name} has SHA-256 {digest}, pinned {PINNED_SHA256}: a threshold changes only with a new "
            "pin, a CHANGELOG entry and the owner's word (AGENTS.md 1.3 and 1.5)")
    loaded: dict[str, Any] = json.loads(content)
    return loaded


_SPEC = load()
THRESHOLDS: dict[str, float] = {name: float(entry["value"]) for name, entry in _SPEC["thresholds"].items()}
MEANING: dict[str, str] = {name: str(entry["meaning"]) for name, entry in _SPEC["thresholds"].items()}
WIDER_ROWS_WIDEN = THRESHOLDS["WIDER_ROWS_WIDEN"]
WIDER_ROWS_CAP = THRESHOLDS["WIDER_ROWS_CAP"]
WIDER_ROWS_MIN = int(THRESHOLDS["WIDER_ROWS_MIN"])
