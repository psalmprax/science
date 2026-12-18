"""Scoring ideas 12 and 13 of the wrong-reports ledger on recorded readings (scripts/eval_contrast_beyond.py): the source
that answers a measurement is the benchmark, and a report is counted by the outcome recorded for its formula."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sympy as sp

from apedp_dyn.discovery_l2 import wider_rows
from apedp_dyn.recursion import curriculum

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["x0", "x1"]


@pytest.fixture(scope="module")
def e() -> Any:
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("eval_contrast_beyond", ROOT / "scripts" / "eval_contrast_beyond.py")
    module = importlib.util.module_from_spec(spec)                                         # type: ignore[arg-type]
    spec.loader.exec_module(module)                                                        # type: ignore[union-attr]
    return module


def _record(terms: list[str], rows: dict[str, np.ndarray], counted: str) -> dict[str, Any]:
    symbols = [sp.Symbol(n) for n in NAMES]
    basis = np.column_stack([np.asarray(sp.lambdify(symbols, sp.sympify(t), "numpy")(*rows["X"].T), dtype=float) for t in terms])
    coef = np.linalg.lstsq(basis, rows["y"], rcond=None)[0]
    text = " + ".join(f"{float(c)!r}*({t})" for c, t in zip(coef, terms, strict=True))
    expr = sp.sympify(text)
    error = float(np.sqrt(np.mean((basis @ coef - rows["y"]) ** 2)) / np.sqrt(np.mean(rows["y"] ** 2)))
    return {"given": text, "law": text, "size": int(sp.count_ops(expr)) + len(expr.atoms(sp.Float)), "table_error": error,
            "counted": counted}


@pytest.fixture(scope="module")
def table(e: Any) -> dict[str, Any]:
    """One made-up table: the route reported a rigid wrong formula and the law is on its list."""
    problem = curriculum.Problem("test|contrast-beyond|0", "x0/(1 + 0.2*x1)", 2, 2, 0.05)
    rows = problem.rows()
    law = _record(["x0/(1 + 0.2*x1)"], rows, wider_rows.THE_LAW)
    wrong = _record(["x0", "x0*x1"], rows, wider_rows.WRONG)
    step = {"reported": True, "law": wrong}
    row = {"key": "k0", "problem_key": problem.key, "inputs": 2, "noise": problem.noise,
           "readings": [{"in_force": step, "no_switch": step, "candidates": [law, wrong]}]}
    return {"problem": problem, "row": row, "law": law, "wrong": wrong}


@pytest.fixture()
def known(e: Any, table: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(e, "_PROBLEMS", {table["problem"].key: table["problem"]})
    return table


def test_the_table_is_drawn_again_from_its_key_and_the_source_adds_the_tables_own_noise(e: Any, table: dict[str, Any]) -> None:
    problem = table["problem"]
    drawn = e.the_table(problem)
    assert np.array_equal(drawn["X"], problem.rows()["X"]) and np.array_equal(drawn["y"], problem.rows()["y"])
    assert drawn["ranges"] == [(curriculum.LOW, curriculum.HIGH)] * 2
    at = np.array([7.0, 7.0])
    first, second = e.source(problem, drawn), e.source(problem, drawn)
    a, b = first(at), first(at)
    assert a != b and a == second(at)                                  # a fresh draw each time, the same for every variant
    elsewhere = e.source(problem, drawn)
    assert elsewhere(np.array([0.5, 0.5])) - 0.5 / 1.1 == pytest.approx(a - 7.0 / 2.4)       # the n-th noise, wherever asked
    readings = np.array([first(at) for _ in range(400)])
    assert np.std(readings) == pytest.approx(problem.noise * drawn["size"], rel=0.15)
    assert np.mean(readings) == pytest.approx(7.0 / 2.4, abs=4 * problem.noise * drawn["size"] / 20)


def test_where_the_law_has_no_value_the_source_gives_no_reading(e: Any) -> None:
    problem = curriculum.Problem("test|contrast-beyond|1", "log(x0 - 0.6)", 1, 2, 0.01)
    measure = e.source(problem, e.the_table(problem))
    assert measure(np.array([0.55])) is None and isinstance(measure(np.array([0.7])), float)


def test_every_variant_reports_for_one_table(e: Any, known: dict[str, Any]) -> None:
    result = e.judged((known["row"], None))
    assert result["pinned"] is True                                   # the wrong formula is rigid: its error bars do not show it
    assert set(result["variants"]) == {e.name_of(mode, n, False) for mode, n in e.modes()}
    assert e.modes() == [("verify", 1), ("verify", 2), ("choose", 1), ("choose", 2)]
    verify = result["variants"][e.name_of("verify", 2, False)]
    assert verify["report"] is None and verify["verdict"] == "refuted"
    choose = result["variants"][e.name_of("choose", 2, False)]
    assert choose["report"]["counted"] == wider_rows.THE_LAW and choose["verdict"] == "confirmed"
    assert 1 <= len(choose["asked"]) <= 2 and choose["asked"][0]["why"] == "split"
    pooled = e.judged((known["row"], [dict(known["law"], source="rival"), {"law": None}]))
    assert set(pooled["variants"]) == {e.name_of(mode, n, rivals) for mode, n in e.modes() for rivals in (False, True)}
    assert pooled["variants"][e.name_of("choose", 2, True)]["report"]["counted"] == wider_rows.THE_LAW


def test_more_measurements_and_another_draw_can_be_asked_for(e: Any, known: dict[str, Any]) -> None:
    more = e.judged((known["row"], None, (3,), "a"))
    assert set(more["variants"]) == {e.name_of("verify", 3, False), e.name_of("choose", 3, False)}
    assert len(more["variants"][e.name_of("choose", 3, False)]["asked"]) <= 3
    problem = known["problem"]
    first, other = e.the_table(problem), e.the_table(problem, "a")
    assert first["seed"] != other["seed"] and np.array_equal(first["X"], other["X"])        # the table itself never changes
    at = np.array([7.0, 7.0])
    assert e.source(problem, first)(at) != e.source(problem, other, "a")(at)
    assert e.source(problem, first)(at) == e.source(problem, first, e.FIRST_DRAW)(at)


def test_the_hybrid_arm_counts_anew_a_report_it_fitted_again_to_a_reading(e: Any, known: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    plain = e.judged((known["row"], None, (2,), e.FIRST_DRAW, (4,)))
    hybrid = plain["variants"][e.name_of("hybrid", 4, False)]
    assert hybrid["report"]["counted"] == wider_rows.THE_LAW and hybrid["verdict"] == "confirmed"
    assert len(hybrid["asked"]) <= 4 and e.name_of("hybrid", 4, False) == "12: hybrid, 4 measurements"

    class Learned:
        def __init__(self) -> None:
            self.report = {"law": known["law"]["law"], "size": 5, "table_error": 0.05, "refitted_from": "the route's formula"}

        def as_dict(self) -> dict[str, Any]:
            return {"verdict": "confirmed", "contenders": 1, "pinned": 1, "confirmed": 1, "asked": []}

    monkeypatch.setattr(e.contrast_beyond, "hybrid", lambda *args, **kwargs: Learned())
    monkeypatch.setattr(e, "recounted", lambda law, problem: wider_rows.ACCURATE_BEYOND)
    again = e.judged((known["row"], None, (2,), e.FIRST_DRAW, (4,)))["variants"][e.name_of("hybrid", 4, False)]
    assert again["report"]["counted"] == wider_rows.ACCURATE_BEYOND      # counted by the truth, not copied from a record
    assert e.refitted([again, hybrid]) == {"accurate, not the law": 1}


def test_tables_are_grouped_by_what_the_benchmark_knows_and_no_step_sees(e: Any, known: dict[str, Any]) -> None:
    row = known["row"]
    off_list = dict(row, key="k2", truth="tanh(x0)", readings=[dict(row["readings"][0], candidates=[known["wrong"]])])
    assert e.on_a_list(row, None) is True and e.on_a_list(off_list, None) is False
    assert e.on_a_list(off_list, [known["law"]]) is True              # the other search found it
    reported = dict(off_list, readings=[{"in_force": {"reported": True, "law": known["law"]}, "candidates": []}])
    assert e.on_a_list(reported, None) is True                        # the route's own report counts
    grouped = e.groups([dict(row, truth="x0/(1 + 0.2*x1)"), off_list], [None, None])
    assert grouped == {"all tables": [0, 1], "the law uses tanh": [1], "the law does not use tanh": [0],
                       "the law is on a list": [0], "the law is on no list": [1]}


def test_the_design_check_hands_over_true_forms_and_reads_no_record(e: Any) -> None:
    check = e.true_forms(6, 0.01)
    assert check["laws"] == 6 == sum(check["verdicts"].values()) and check["seed"] == e.DESIGN_SEED
    assert set(check["verdicts"]) <= {"confirmed", "not pinned", "refuted", "not confirmed"}
    assert check["verdicts"].get("confirmed", 0) >= 4                 # a true law in its own form is mostly kept
    assert e.true_forms(6, 0.0)["verdicts"] == {"confirmed": 6}


def test_the_three_kinds_sum_to_the_reports_and_the_wrong_share_carries_its_bound(e: Any) -> None:
    def law(counted: str) -> dict[str, Any]:
        return {"law": "x0", "counted": counted}

    reference = [law(wider_rows.THE_LAW), law(wider_rows.WRONG), law(wider_rows.WRONG), law(wider_rows.ACCURATE_BEYOND), None]
    reports = [law(wider_rows.THE_LAW), None, law(wider_rows.WRONG), law(wider_rows.NOT_TESTABLE_BEYOND), law(wider_rows.THE_LAW)]
    asked = [[{"reading": 1.0, "why": "split"}, {"reading": None, "why": "check"}], [], [{"reading": 2.0, "why": "check"}], [], []]
    t = e.tally(reports, reference, asked)
    assert t["reports"] == 4 == sum(t[kind] for kind in e.KINDS)
    assert (t[wider_rows.THE_LAW], t["accurate, not the law"], t[wider_rows.WRONG]) == (2, 1, 1)
    assert t["laws_kept"] == [1, 1] and t["wrong_left"] == [1, 2] and t["laws_gained"] == 1
    assert t["wrong_share"] == 0.25 and 0.25 < t["wrong_share_upper_bound"] < 1.0
    assert (t["measurements"], t["measurements_per_table"], t["no_reading"], t["why"]) == (3, 0.6, 1, {"split": 1, "check": 2})
    nothing = e.tally([None, None], [None, law(wider_rows.WRONG)])
    assert nothing["reports"] == 0 and nothing["wrong_share"] is None and "measurements" not in nothing
    with pytest.raises(ValueError, match="not scored"):
        e.kind_of({"law": "x0", "counted": "unscored"})


def test_the_run_writes_every_variant_by_noise_level(e: Any, known: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    record = tmp_path / "record.json"
    failed = dict(known["row"], key="k1", readings=[{"seed": 0, "error": "TimeoutError"}])
    record.write_text(json.dumps({"rows": [known["row"], failed]}), encoding="utf-8")
    rivals = tmp_path / "rivals.json"
    rivals.write_text(json.dumps({"rows": [{"problem_key": known["problem"].key,
                                            "arms": {"in force's functions": {"candidates": [known["law"]]}}}]}), encoding="utf-8")
    out = tmp_path / "out.json"
    assert e.main([str(record), "--rivals", str(rivals), "--out", str(out), "--jobs", "1"]) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["tables"] == 1 and written["development_not_a_result"] is True          # a reading that failed is not scored
    tallies = written["by_noise"]["0.05"]
    assert tallies[e.IN_FORCE]["wrong"] == 1 and tallies[e.PINNED]["wrong"] == 1
    assert tallies[e.name_of("verify", 2, False)]["reports"] == 0
    assert tallies[e.name_of("choose", 2, True)][wider_rows.THE_LAW] == 1 and tallies[e.name_of("choose", 2, True)]["laws_gained"] == 1
    for name, t in tallies.items():
        assert t["reports"] == sum(t[kind] for kind in e.KINDS), name
    assert e.IDENTIFIABLE + e.RIVALS in tallies and e.PINNED_IDENTIFIABLE in tallies
    assert written["rows"][0]["variants"][e.name_of("choose", 2, False)]["kind"] == wider_rows.THE_LAW
    assert (written["measurements"], written["draw"]) == ([1, 2], e.FIRST_DRAW)
    assert set(written["by_group"]) == set(e.GROUPS[1:])
    listed = written["by_group"]["the law is on a list"]["0.05"]
    assert listed[e.IN_FORCE]["tables"] == 1 and listed[e.name_of("choose", 2, True)][wider_rows.THE_LAW] == 1
    assert written["by_group"]["the law is on no list"]["0.05"][e.IN_FORCE]["tables"] == 0
    assert e.main(["--true-forms", "2", "--noise", "0.0"]) == 0
    # a record of the views arm: 'plain' leaves out what the views added, so the law it holds is not a contender
    viewed = tmp_path / "viewed.json"
    viewed.write_text(json.dumps({"rows": [{"problem_key": known["problem"].key, "arms": {"with views": {
        "candidates": [dict(known["wrong"], view="plain"), dict(known["law"], view="log")]}}}]}), encoding="utf-8")
    lone = dict(known["row"], readings=[dict(known["row"]["readings"][0], candidates=[known["wrong"]])])
    record.write_text(json.dumps({"rows": [lone]}), encoding="utf-8")
    name = e.name_of("choose", 2, True)
    for views, laws in (("all", 1), ("plain", 0)):
        assert e.main([str(record), "--rivals", str(viewed), "--rival-arm", "with views", "--rival-views", views,
                       "--out", str(out), "--jobs", "1", "--hybrid", "4"]) == 0
        written = json.loads(out.read_text(encoding="utf-8"))
        assert written["by_noise"]["0.05"][name][wider_rows.THE_LAW] == laws and written["rival_views"] == views
        assert e.name_of("hybrid", 4, True) in written["by_noise"]["0.05"] and written["hybrid"] == [4]
    with pytest.raises(SystemExit):
        e.main([])
    assert "reports = law + accurate + wrong" in capsys.readouterr().out
