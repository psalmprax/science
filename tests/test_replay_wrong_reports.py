"""The wrong-report loop's replay bench (scripts/replay_wrong_reports.py): recorded candidates replayed through the
route give its recorded report again, and variants are compared on the same candidates."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> Any:
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)                                         # type: ignore[arg-type]
    spec.loader.exec_module(module)                                                        # type: ignore[union-attr]
    return module


def test_replaying_a_reading_s_candidates_gives_its_recorded_report_and_the_pooled_variants_run(tmp_path: Path) -> None:
    diagnosis, replay = _load("run_wrong_report_diagnosis"), _load("replay_wrong_reports")
    assert diagnosis.main(["run", "--out", str(tmp_path / "d"), "--stub", "--limit", "2"]) == 0
    assert diagnosis.main(["collect", "--out", str(tmp_path / "d")]) == 0
    record = tmp_path / "d" / "wrong_report_diagnosis.json"
    assert replay.main(["run", "--record", str(record), "--out", str(tmp_path / "r")]) == 0
    assert replay.main(["collect", "--record", str(record), "--out", str(tmp_path / "r")]) == 0
    result = json.loads((tmp_path / "r" / "wrong_report_replay.json").read_text(encoding="utf-8"))
    assert result["development_not_a_result"] and result["summary"]["tables"] == 2
    assert result["summary"]["replay_matches_reading_0"] == 2 and result["summary"]["errors"] == 0
    assert {"in_force", "pooled", "pooled_no_switch"} <= set(result["replays"][0]["counted"])


def test_the_route_s_own_first_pass_is_not_replayed_as_a_search() -> None:
    replay = _load("replay_wrong_reports")
    reading = {"candidates": [{"given": "x0", "source": "first_pass"}, {"given": "x0**2", "source": "search"}, {"source": "search"}]}
    assert replay.searched(reading) == ["x0**2"]
