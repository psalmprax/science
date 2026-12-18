"""The thresholds named since the first file of them was frozen: pinned, and why they are in a second file."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from apedp_dyn.conf import discovery_checks, discovery_checks_additions

ROOT = Path(__file__).resolve().parents[1]


def test_the_file_is_the_one_pinned_and_names_each_threshold() -> None:
    loaded = discovery_checks_additions.load()
    assert loaded["name"] == "discovery_checks_additions_v1" and loaded["adds_to"] == "discovery_checks_v1"
    assert set(discovery_checks_additions.THRESHOLDS) == {"WIDER_ROWS_WIDEN", "WIDER_ROWS_CAP", "WIDER_ROWS_MIN"}
    assert all(len(text) > 40 for text in discovery_checks_additions.MEANING.values())
    assert all(entry["defined_before_as"] for entry in loaded["thresholds"].values())
    assert (discovery_checks_additions.WIDER_ROWS_WIDEN, discovery_checks_additions.WIDER_ROWS_CAP,
            discovery_checks_additions.WIDER_ROWS_MIN) == (0.5, 10.0, 200)
    assert isinstance(discovery_checks_additions.WIDER_ROWS_MIN, int)


def test_a_changed_file_fails_loudly(tmp_path, monkeypatch) -> None:
    copy = tmp_path / "discovery_checks_additions_v1.json"
    shutil.copy(discovery_checks_additions.SPEC_PATH, copy)
    copy.write_text(copy.read_text().replace('"value": 0.5', '"value": 0.1'))        # a narrower trial
    monkeypatch.setattr(discovery_checks_additions, "SPEC_PATH", copy)
    with pytest.raises(discovery_checks_additions.DiscoveryChecksAdditionsIntegrityError, match="owner's word"):
        discovery_checks_additions.load()


def test_no_name_of_the_first_file_is_repeated() -> None:
    """One name, one value: an older threshold is imported from the older module."""
    assert not set(discovery_checks_additions.THRESHOLDS) & set(discovery_checks.THRESHOLDS)


def test_the_first_file_is_held_by_a_frozen_plan_which_is_why_there_is_a_second() -> None:
    """If this fails the first file has changed, and PREREG-MMLM-ORDER-2026-11's own check fails with it."""
    frozen = json.loads((ROOT / "preregistration" / "DIGEST-MMLM-ORDER.json").read_text(encoding="utf-8"))["sha256"]
    assert frozen["specifications/discovery_checks_v1.json"] == discovery_checks.PINNED_SHA256
    assert "apedp_dyn/conf/discovery_checks.py" in frozen
    assert "specifications/discovery_checks_additions_v1.json" not in frozen


def test_it_is_not_under_the_trustees_seal_and_says_so(tmp_path, monkeypatch) -> None:
    manifest = json.loads((ROOT / "specifications" / "governance_manifest.json").read_text(encoding="utf-8"))
    listed = [e for e in manifest.get("also_sealed", []) if e.get("file") == "discovery_checks_additions_v1.json"]
    status = discovery_checks_additions.manifest_status()
    assert status["listed"] == bool(listed)
    assert discovery_checks_additions.SIGNED_BY_TRUSTEES == (bool(listed) and listed[0]["sha256"] == discovery_checks_additions.PINNED_SHA256)

    def with_manifest(payload: dict) -> dict:
        path = tmp_path / "governance_manifest.json"
        path.write_text(json.dumps(payload))
        monkeypatch.setattr(discovery_checks_additions, "MANIFEST_PATH", path)
        return discovery_checks_additions.manifest_status()

    entry = {"spec_id": "discovery_checks_additions_v1", "file": "discovery_checks_additions_v1.json",
             "sha256": discovery_checks_additions.PINNED_SHA256}
    assert with_manifest({"also_sealed": []})["listed"] is False
    sealed = with_manifest({"also_sealed": [entry]})
    assert sealed["listed"] and not sealed["drift"]
    assert with_manifest({"also_sealed": [{**entry, "sha256": "1" * 64}]})["drift"] is True
    monkeypatch.setattr(discovery_checks_additions, "MANIFEST_PATH", tmp_path / "missing.json")
    assert discovery_checks_additions.manifest_status()["listed"] is False


def test_the_request_to_the_trustees_is_untouched_by_it() -> None:
    """The message they are asked to sign names two files; this one is not among them."""
    request = (ROOT / "docs" / "GOVERNANCE_RESIGNING_REQUEST.md").read_text(encoding="utf-8")
    assert discovery_checks.PINNED_SHA256 in request
    assert "discovery_checks_additions" not in request
