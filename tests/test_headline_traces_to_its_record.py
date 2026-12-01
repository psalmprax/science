"""The headline table of README.md and docs/MEASURED_STATUS.md is computed from its record, not typed.

An outside review of 1 December 2026 asked that every number a reader is shown be traceable to a committed file by a
test. This pins the first one: the table "What the system does today", per noise level, against
``benchmarks/no_switch/rehearsal.json``.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _from_the_record() -> dict[str, tuple[int, ...]]:
    record = json.loads((ROOT / "benchmarks" / "no_switch" / "rehearsal.json").read_text(encoding="utf-8"))
    out = {}
    for noise, label in ((0.0, "0"), (0.01, "1 %")):
        rows = [r for r in record["rows"] if r["noise"] == noise]
        kinds = Counter(r["outcomes"]["in_force"] for r in rows)
        reported = len(rows) - kinds["nothing"]
        out[label] = (len(rows), reported, kinds["the law"], kinds["accurate beyond its table"], kinds["wrong"])
    return out


@pytest.mark.parametrize("page", ["README.md", "docs/MEASURED_STATUS.md"])
def test_the_headline_table_is_what_the_record_says(page: str) -> None:
    text = (ROOT / page).read_text(encoding="utf-8")
    section = text.split("## What the system does today, in one table", 1)[1].split("\n## ", 1)[0]
    shown = {}
    for line in section.splitlines():
        match = re.match(r"^\| (0|1 %) \|(.*)\|$", line)
        if match:
            shown[match.group(1)] = tuple(int(n) for n in re.findall(r"(?<![\d.])(\d+)(?: \(|\s*\||\*\*)", match.group(2) + "|"))[:5]
    assert shown == _from_the_record(), (shown, _from_the_record())
