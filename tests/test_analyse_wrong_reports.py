"""The offline analysis of the wrong-report ledger's ideas (scripts/analyse_wrong_reports.py): each rule uses only what a
reading has in production, and counts only through the outcome recorded for each law."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _analysis() -> Any:
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("analyse_wrong_reports", ROOT / "scripts" / "analyse_wrong_reports.py")
    module = importlib.util.module_from_spec(spec)                                         # type: ignore[arg-type]
    spec.loader.exec_module(module)                                                        # type: ignore[union-attr]
    return module


def _law(text: str, counted: str, size: int = 5, error: float = 0.01) -> dict[str, Any]:
    return {"law": text, "counted": counted, "size": size, "table_error": error}


def _row(first: dict[str, Any] | None, second: dict[str, Any] | None, candidates: list[dict[str, Any]] = ()) -> dict[str, Any]:
    def reading(law: dict[str, Any] | None) -> dict[str, Any]:
        step = {"reported": law is not None, "law": law}
        return {"in_force": step, "no_switch": step, "candidates": list(candidates)}
    return {"inputs": 1, "readings": [reading(first), reading(second)]}


def test_a_law_both_readings_reach_is_kept_and_one_reached_once_is_withheld() -> None:
    a = _analysis()
    same = _row(_law("2.0*x0 + 1.0", "the law"), _law("2.01*x0 + 0.99", "the law"))
    once = _row(_law("x0**2*0.3 + 1.1", "wrong"), _law("exp(0.4*x0)", "wrong"))
    assert a.stable(a.in_force, "form")(same) is not None
    assert a.stable(a.in_force, "form")(once) is None
    assert a.stable(a.in_force, "beyond")(same) is not None


def test_a_law_with_a_rival_as_small_and_as_good_that_parts_from_it_beyond_the_table_is_withheld() -> None:
    a = _analysis()
    rival = {**_law("exp(0.5*x0)", "wrong", size=4, error=0.01), "source": "search"}
    row = _row(_law("0.2*x0**2 + 1.0", "wrong", size=6, error=0.01), None, [rival])
    assert a.identifiable(a.in_force, 0.1)(row) is None
    larger = {**rival, "size": 9}
    assert a.identifiable(a.in_force, 0.1)(_row(_law("0.2*x0**2 + 1.0", "wrong", 6), None, [larger])) is not None


def test_the_tally_counts_against_the_route_in_force_by_the_ledger_s_kill_criterion() -> None:
    a = _analysis()
    rows = [_row(_law("x0", "the law"), _law("x0", "the law")) for _ in range(9)]
    rows += [_row(_law("x0**2", "wrong"), _law("exp(x0)", "wrong")) for _ in range(3)]
    result = a.tally(rows, a.stable(a.in_force, "form"))
    assert (result["reported"], result["the_law"], result["wrong"]) == (9, 9, 0)
    assert result["laws_kept"] == "9 of 9" and result["wrong_removed"] == "3 of 3" and result["survives_kill_criterion"]


def test_a_law_no_shorter_in_bits_than_a_rival_of_another_form_is_withheld() -> None:
    a = _analysis()
    law = _law("0.2*x0**2 + 1.0", "wrong", size=6, error=0.0100)
    close = {**_law("exp(0.5*x0)", "wrong", size=4, error=0.0101), "source": "search"}
    far = {**_law("exp(0.5*x0)", "wrong", size=4, error=0.5), "source": "search"}
    assert a.margin(a.in_force, 10.0)(_row(law, None, [close])) is None
    assert a.margin(a.in_force, 10.0)(_row(law, None, [far])) is not None
    assert a.margin(a.in_force, 10.0)(_row(law, None, [])) is not None                    # no rival: nothing to beat


def test_a_missed_law_is_learnable_when_it_is_shorter_in_bits_than_every_candidate() -> None:
    a = _analysis()
    from apedp_dyn.recursion import curriculum

    problem = curriculum.Problem("learnability|test", "1.3*x0 + 0.7", 1, 1, 0.01)
    found = {"problem_key": problem.key, "inputs": 1, "readings": [{"candidates": [_law("1.3*x0 + 0.7", "the law", 4, 0.01)]}]}
    bloated = {"problem_key": problem.key, "inputs": 1, "readings": [{"candidates": [_law("x0 + 0.1*x0**2", "wrong", 30, 0.012)]}]}
    tight = {"problem_key": problem.key, "inputs": 1, "readings": [{"candidates": [_law("x0", "wrong", 1, 1e-9)]}]}
    out = a.learnability([found, bloated, tight], {problem.key: problem})
    assert out == {"tables": 3, "found": 1, "missed_learnable": 1, "missed_not_preferred": 1}


def test_rivals_from_another_search_join_the_first_reading_only() -> None:
    a = _analysis()
    row = {"problem_key": "k", "noise": 0.01, "inputs": 1,
           "readings": [{"candidates": [{"law": "x0"}]}, {"candidates": [{"law": "x0**2"}]}]}
    record = {"rows": [{"problem_key": "k", "arms": {"main": {"candidates": [{"law": "exp(x0)"}, {"law": None}]}}}]}
    out = a.with_rivals([row], record, "main")[0]
    assert [c["law"] for c in out["readings"][0]["candidates"]] == ["x0", "exp(x0)"]
    assert out["readings"][0]["candidates"][1]["source"] == "rival" and out["readings"][1] == row["readings"][1]
    assert [c["law"] for c in row["readings"][0]["candidates"]] == ["x0"]


def test_a_law_on_the_list_but_not_reported_is_given_one_reason() -> None:
    a = _analysis()
    law = {"law": "x0", "counted": "the law", "size": 5, "table_error": 0.01}
    look = {"law": "x0**2", "counted": "accurate beyond its table", "size": 3, "table_error": 0.01}

    def row(chosen: dict | None, reported: dict | None, second: list | None = None) -> dict:
        first = {"candidates": [law, look] if chosen is not False else [], "route_law": chosen,
                 "in_force": {"reported": reported is not None, "law": reported}}
        return {"readings": [first, {"candidates": second or []}]}

    rows = [row(law, law), row(look, look), row(None, None), row(dict(law), dict(look, size=6)),
            row(False, None, [law])]
    out = a.lost_laws(rows, 700)
    assert out["tables"] == 5 and out["law on the first reading's list"] == 4 and out["reported as the law"] == 1
    assert out["a shorter lookalike was chosen"] == 1 and out["nothing was reported"] == 1
    assert out["the law was chosen, then replaced"] == 1 and out["law only on the second reading's list"] == 1
