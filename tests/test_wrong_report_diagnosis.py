"""The development runner of the wrong-report research loop (scripts/run_wrong_report_diagnosis.py)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _runner() -> Any:
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("run_wrong_report_diagnosis", ROOT / "scripts" / "run_wrong_report_diagnosis.py")
    module = importlib.util.module_from_spec(spec)                                         # type: ignore[arg-type]
    spec.loader.exec_module(module)                                                        # type: ignore[union-attr]
    return module


def test_its_tables_are_fresh_development_tables_and_not_the_rehearsal_s() -> None:
    run = _runner()
    drawn = run.problems()
    assert len(drawn) == run.DRAWN and run.SEED != run.nsb.REHEARSAL_SEED
    assert not {p.text for p in drawn} >= set(run.nsb.rehearsed_laws())                 # another draw, not the same one


def test_a_reading_keeps_every_candidate_refitted_and_counted(tmp_path: Path) -> None:
    run = _runner()
    assert run.main(["run", "--out", str(tmp_path), "--stub", "--limit", "1"]) == 0
    assert run.main(["collect", "--out", str(tmp_path)]) == 0
    import json

    record = json.loads((tmp_path / "wrong_report_diagnosis.json").read_text(encoding="utf-8"))
    assert record["development_not_a_result"] and record["summary"]["tables"] == 1
    row = record["rows"][0]
    assert row["truth"] and len(row["readings"]) == len(run.READINGS)
    for reading in row["readings"]:
        assert reading["candidates"], "the search's candidates are kept"
        assert all({"law", "size", "counted", "source"} <= set(c) or "error" in c for c in reading["candidates"])
        assert {"reported", "law", "switched", "why"} <= set(reading["in_force"])


def test_the_two_readings_are_compared_law_for_law() -> None:
    run = _runner()
    law = {"law": "x0 + 1", "counted": "wrong"}
    rows = [{"readings": [{"in_force": {"law": law}}, {"in_force": {"law": law}}]},
            {"readings": [{"in_force": {"law": law}}, {"in_force": {"law": {"law": "x0", "counted": "wrong"}}}]},
            {"readings": [{"in_force": {"law": law}}, {"in_force": {"law": None}}]}]
    agreement = run.summarise(rows)["in_force_agreement"]
    assert agreement == {"wrong | different laws": 1, "wrong | reported by one reading only": 1, "wrong | same law": 1}


def test_the_red_team_set_reads_the_trap_generator_s_tables(tmp_path: Path) -> None:
    run = _runner()
    traps = run.problems("traps")
    assert len(traps) == run.TRAPS and all("|trap|" in p.key for p in traps)
    assert run.main(["run", "--set", "traps", "--out", str(tmp_path), "--stub", "--limit", "1"]) == 0
    assert run.main(["collect", "--set", "traps", "--out", str(tmp_path)]) == 0
    import json

    record = json.loads((tmp_path / "wrong_report_diagnosis.json").read_text(encoding="utf-8"))
    assert record["set"] == "traps" and record["rows"][0]["set"] == "traps"


def test_round_two_is_a_fresh_draw_all_at_one_percent_noise() -> None:
    run = _runner()
    second = run.problems("drawn2")
    assert len(second) == run.DRAWN_2 and {p.noise for p in second} == {0.01}
    assert not {p.text for p in second} & {p.text for p in run.problems("drawn")} or run.SEED_2 != run.SEED
    assert all("|drawn2" in p.key for p in second)
