"""The S5 runner's summary: the law among S5's candidates against the search in force, per set and noise level."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_search_recall", ROOT / "scripts" / "run_search_recall.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_search_recall"] = module
    spec.loader.exec_module(module)
    return module


def test_the_summary_compares_s5_with_the_search_in_force(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _runner()
    from apedp_dyn.recursion import curriculum

    problem = curriculum.Problem("recall|test", "1.3*x0 + 0.7", 1, 1, 0.01)
    law = {"law": "1.3*x0 + 0.7", "counted": "the law", "size": 4, "table_error": 0.01}
    before = {problem.key: {"problem_key": problem.key, "inputs": 1,
                            "readings": [{"seconds": 200.0, "candidates": [dict(law, counted="wrong", size=30, table_error=0.012)]},
                                         {"seconds": 210.0, "candidates": []}]}}
    monkeypatch.setattr(r, "tables", lambda sets=("drawn",): [("drawn", problem)])
    monkeypatch.setattr(r, "_in_force", lambda which: before if which == "drawn" else {})
    arms = {"in force's functions": {"seconds": 20.0, "found": True, "shortest": "the law", "candidates": [law]},
            "with tanh": {"seconds": 25.0, "found": False, "shortest": "wrong", "candidates": []}}
    row = {"set": "drawn", "problem_key": problem.key, "noise": 0.01, "inputs": 1, "arms": arms}
    out = r.summarise([row])["drawn at noise 0.01"]
    assert out["tables"] == 1 and out["law among the search in force's candidates (reading 0)"] == 0
    assert out["learnable misses of the search in force"] == 1
    fair, more = out["in force's functions"], out["with tanh"]
    assert fair["law among S5's candidates"] == 1 and fair["learnable misses found by S5"] == 1
    assert fair["S5's shortest description, counted"] == {"the law": 1}
    assert more["law among S5's candidates"] == 0 and more["S5 or reading 0"] == 0


def test_the_main_arm_has_only_the_functions_of_the_search_in_force() -> None:
    r = _runner()
    from apedp_dyn.proposers import pysr_proposer

    fair = set(r.ARMS["in force's functions"])
    assert "tanh" not in fair and "tanh" not in pysr_proposer.UNARY
    assert {"sqrt", "exp", "log", "sin"} <= fair and {"sqrt", "exp", "log", "sin"} <= set(pysr_proposer.UNARY)


def test_round_two_tables_are_a_set_of_their_own_and_compared_with_round_two() -> None:
    r = _runner()
    assert "drawn2" in r.SETS and "drawn2" not in r.DEFAULT_SETS
    assert r.RECORDS["drawn2"].name == "round2.json" and r.RECORDS["drawn2"].exists()


def test_the_views_arm_says_which_part_each_candidate_came_from(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _runner()
    from apedp_dyn.recursion import curriculum, view_search

    problem = curriculum.Problem("recall|views", "0.7*x0**2*x1", 2, 2, 0.01)
    candidates = [{"law": "x0 + x1", "bits": -10.0, "view": "plain"}, {"law": "0.7*x0**2*x1", "bits": -4000.0, "view": "log"}]
    monkeypatch.setattr(view_search, "search", lambda X, y, names, functions: {
        "candidates": candidates, "seconds": 20.0, "view_seconds": 2.0, "leaves": 700, "bank": 60000, "views": {"log": 5}})
    arm = r.read("drawn3", problem, (r.VIEWS_ARM,))["arms"][r.VIEWS_ARM]
    assert [c["view"] for c in arm["candidates"]] == ["plain", "log"]
    assert arm["found"] is True and arm["found_without_views"] is False       # only the log view has the law
    assert (arm["view_seconds"], arm["views"]) == (2.0, {"log": 5})


def test_round_three_is_summarised_before_the_readings_in_force_are_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _runner()
    assert {"drawn3", "traps3"} <= set(r.SETS) and not {"drawn3", "traps3"} & set(r.DEFAULT_SETS)
    assert (r.RECORDS["drawn3"].name, r.RECORDS["traps3"].name) == ("round3.json", "traps3.json")
    monkeypatch.setattr(r, "tables", lambda sets=(): [])
    monkeypatch.setattr(r, "_in_force", lambda which: None)
    views = {"seconds": 20.0, "view_seconds": 2.0, "found": True, "found_without_views": False, "shortest": "wrong", "candidates": []}
    rows = [{"set": "traps3", "problem_key": "k", "noise": 0.01, "inputs": 1, "arms": {r.VIEWS_ARM: views}}]
    out = r.summarise(rows)["traps3 at noise 0.01"]
    assert out["tables"] == 1 and out["the search in force"] == "not recorded yet"
    assert out[r.VIEWS_ARM] == {"law among the candidates": 1, "CPU seconds, median": 20.0,
                                "law among S5's candidates alone": 0, "CPU seconds of the views, median": 2.0}


def test_with_the_readings_on_record_the_views_are_counted_beside_one_reading_in_force(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _runner()
    from apedp_dyn.recursion import curriculum

    first = curriculum.Problem("recall|views|1", "0.7*x0**2*x1", 2, 2, 0.01)      # only a view has the law
    second = curriculum.Problem("recall|views|2", "1.3*x0 + 0.7", 1, 1, 0.01)     # only the search in force has it
    third = curriculum.Problem("recall|views|3", "0.4*x0", 1, 1, 0.01)            # its reading in force is not on record
    law = {"law": "1.3*x0 + 0.7", "counted": "the law", "size": 4, "table_error": 0.01}
    before = {first.key: {"problem_key": first.key, "inputs": 2, "readings": [{"seconds": 200.0, "candidates": []}]},
              second.key: {"problem_key": second.key, "inputs": 1, "readings": [{"seconds": 180.0, "candidates": [law]}]}}
    monkeypatch.setattr(r, "tables", lambda sets=("drawn3",): [("drawn3", p) for p in (first, second, third)])
    monkeypatch.setattr(r, "_in_force", lambda which: before)

    def arm(found: bool, plain: bool, seconds: float) -> dict[str, object]:
        return {r.VIEWS_ARM: {"seconds": seconds, "view_seconds": 4.0, "found": found, "found_without_views": plain,
                              "shortest": "wrong", "candidates": []}}

    rows = [{"set": "drawn3", "problem_key": p.key, "noise": 0.01, "inputs": p.inputs, "arms": a}
            for p, a in ((first, arm(True, False, 30.0)), (second, arm(False, False, 20.0)), (third, arm(True, True, 26.0)))]
    out = r.summarise(rows)["drawn3 at noise 0.01"]
    assert out["tables"] == 2 and out["law among the search in force's candidates (reading 0)"] == 1
    assert "either reading in force" not in out                 # one reading a table was recorded
    views = out[r.VIEWS_ARM]
    assert (views["law among S5's candidates alone"], views["law among the candidates with views"]) == (0, 1)
    assert (views["S5 or reading 0"], views["S5 with views, or reading 0"]) == (1, 2)
    assert views["learnable misses found with views"] == 1
    assert views["every table read"] == {"tables": 3, "law among S5's candidates alone": 1, "law among the candidates with views": 2}
    assert (views["CPU seconds, median"], views["CPU seconds of the views, median"]) == (25.0, 4.0)
