"""Audit-only tests for the standalone lab report."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from html.parser import HTMLParser

import pytest

from apedp_dyn.lab.report import render_report


def _report():
    return {
        "schema": "apedp.lab.v1",
        "study_id": "Study 04",
        "domain": "Kinematics",
        "dataset_id": "trajectories",
        "slice_id": "independent",
        "status": "unique",
        "reason": "The predictions differ most near the endpoints.",
        "winner": "volume",
        "candidates": [
            {
                "id": "distance",
                "proposer": "Polynomial",
                "formula": "x**2",
                "development_rmse": 0.02,
                "trial_count": 8,
                "predictions": [2, 4, 7, 9, 6, 8, 2, 1],
            },
            {
                "id": "volume",
                "proposer": "Geometric",
                "formula": "2*x + 1",
                "development_rmse": 0.1,
                "trial_count": 16,
                "predictions": [1, 7, 3, 10, 4, 8, 6, 4],
            },
        ],
        "experiments": [
            {
                "row": i,
                "cost": i + 1,
                "disagreement": i / 2,
                "observed": value,
                "coordinates": {"x": i},
            }
            for i, value in enumerate([1.3, 6.8, 3.8, 9.5, 5, 8.2, 5.7, None])
        ],
        "proof": {"status": "proved", "method": "polynomial", "left": "x+x", "right": "2*x"},
        "provenance": {"record_sha256": "a" * 64},
        "referee": {"rows_read": 7},
    }


class _Resources(HTMLParser):
    def handle_starttag(self, tag, attrs):
        assert tag not in {"link", "img", "iframe", "embed", "base", "object"}
        for k, v in attrs:
            assert not k.startswith("on")
            assert k != "src"
            if k == "href":
                assert v.startswith("#")


def test_export_is_deterministic_offline_and_csp_binds_scripts_and_styles():
    record = _report()
    html = render_report(record)
    assert html == render_report(record)
    _Resources().feed(html)
    assert "default-src 'none'" in html
    assert "innerHTML" not in html
    for tag in ("script", "style"):
        (code,) = re.findall(f"<{tag}>(.*?)</{tag}>", html, re.S)
        checksum = base64.b64encode(hashlib.sha256(code.encode()).digest()).decode()
        assert f"{tag}-src 'sha256-{checksum}'" in html


def test_record_round_trips_as_inert_json():
    record = _report()
    payload = '</sCRipt><img src=x onerror=alert(1)> & "π" @@JS@@\u2028'
    record["study_id"] = payload
    record["candidates"][0]["formula"] = payload
    record["warnings"] = [payload]
    record["provenance"][payload] = payload
    html = render_report(record)
    assert payload not in html
    _Resources().feed(html)
    raw = html.split('<script id="snapshot" type="application/json">')[1].split("</script>")[0]
    assert "<" not in raw
    assert json.loads(raw) == record


def test_wrong_schema_and_nonfinite_data_are_refused():
    with pytest.raises(ValueError, match=r"apedp\.lab\.v1"):
        render_report({})
    with pytest.raises(ValueError):
        render_report(dict(_report(), experiments=[{"observed": float("inf")}]))


@pytest.mark.parametrize(
    "status", ["planned", "incomplete_search", "invalid_evidence", "no_survivor", "inconclusive"]
)
def test_empty_screens_remain_replayable(status):
    data = {"schema": "apedp.lab.v1", "status": status, "candidates": [], "experiments": []}
    html = render_report(data)
    assert json.dumps(data) in html
    assert "Development screen only" in html
