"""The route in force without its switch (apedp_dyn/discovery_l2/no_switch_route.py): not in force, not tested blind."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from apedp_dyn.discovery_l2 import no_switch_route, refined_search, vouched_route_v2, vouching_v2

RNG = np.random.default_rng(0)
X = {"x": RNG.uniform(1.0, 5.0, 400)}
Y = 2.0 * X["x"] + 1.0 + 0.01 * RNG.standard_normal(400)
POOL = RNG.uniform(1.0, 5.0, (60, 1))
RIGHT, CURVED = "2.0*x + 1.0", "1.9*x**1.1"


def _record(taken: str = RIGHT, route: str = "refined") -> dict[str, Any]:
    contrast = SimpleNamespace(verdict="equivalent_class", survivor=taken, equivalent=[CURVED])
    path = SimpleNamespace(action="equivalent_class", law=taken, rejected_law=None, contrast=contrast,
                           candidates=[{"formula": taken}, {"formula": CURVED}])
    law, _ = refined_search.confirmed_and_pruned(taken, ["x"], np.column_stack([X["x"]]), Y, "relative")
    return {"route": route, "main_search": path, "refined": SimpleNamespace(path=path, units={}), "law": str(law),
            "reported": True, "action": "equivalent_class", "tentative_law": None, "law_as_confirmed": str(law)}


def _checks_say(monkeypatch: pytest.MonkeyPatch, law: str | None, switched: bool) -> None:
    def vouch(*_: Any, **__: Any) -> Any:
        return vouching_v2.Vouched(law, "another member of the class is reported: the first failed a test" if switched else "",
                                   switched)

    monkeypatch.setattr(vouched_route_v2.vouching_v2, "vouch", vouch)


def test_where_the_checks_would_switch_nothing_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    _checks_say(monkeypatch, CURVED, switched=True)
    record = _record()
    in_force = vouched_route_v2.checked(record, X, Y, POOL)
    assert in_force["reported"] is True and in_force["law"] == CURVED                     # the route in force switches
    out = no_switch_route.checked(record, X, Y, POOL)
    assert out["reported"] is False and out["law"] is None and out["tentative_law"] == CURVED
    assert out["tentative_reason"].startswith(no_switch_route.NOT_SWITCHED)
    assert out["vouching"]["withheld_instead_of_switching"] is True and out["vouching"]["switched"] is True


def test_every_other_reading_is_the_route_in_force_s(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record()
    for law in (record["law"], None):                                                      # vouched for, and refused
        _checks_say(monkeypatch, law, switched=False)
        in_force, mine = vouched_route_v2.checked(record, X, Y, POOL), no_switch_route.checked(record, X, Y, POOL)
        assert (mine["reported"], mine["law"], mine.get("tentative_law")) == (in_force["reported"], in_force["law"],
                                                                               in_force.get("tentative_law"))
        assert "withheld_instead_of_switching" not in mine["vouching"]
    other = _record(route="main_search")                                                   # a route the checks were not measured on
    assert no_switch_route.checked(other, X, Y, POOL)["reported"] is True


def test_it_only_withholds_it_never_reports_what_the_route_in_force_would_not() -> None:
    record = _record()
    in_force, mine = vouched_route_v2.checked(record, X, Y, POOL), no_switch_route.checked(record, X, Y, POOL)
    assert not mine["reported"] or (in_force["reported"] and mine["law"] == in_force["law"])


# ---------------------------------------------------------------- the runner, after the cold review of 30 November
def _runner() -> Any:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_no_switch_blind.py"
    spec = importlib.util.spec_from_file_location("run_no_switch_blind", path)
    module = importlib.util.module_from_spec(spec)                                         # type: ignore[arg-type]
    spec.loader.exec_module(module)                                                        # type: ignore[union-attr]
    return module


def _rows(arm: str, kinds: dict[str, int]) -> list[dict[str, Any]]:
    return [{"arm": arm, "switched": True, "outcomes": {"in_force": kind, "no_switch": "nothing"}}
            for kind, count in kinds.items() for _ in range(count)]


def test_every_report_made_by_switching_is_in_s_and_each_kind_is_counted_apart() -> None:
    run = _runner()
    rows = _rows("drawn", {"wrong": 12, "the law": 1, "accurate beyond its table": 5, "accurate, not testable beyond its table": 2,
                           run.UNSCORED: 1})
    found = run.verdict(rows)
    assert (found["switched_reports"], found["wrong"], found["the_law"]) == (21, 12, 1)
    assert (found["accurate_beyond"], found["not_testable_beyond"], found["could_not_be_scored"]) == (5, 2, 1)
    assert found["proposal"] == run.ADOPT                    # accurate beyond the table is reported and does not block


def test_the_reviewer_s_arm_cannot_make_the_proposal_alone() -> None:
    run = _runner()
    drawn = _rows("drawn", {"wrong": 2, "the law": 2})                                     # W < 2 L on the drawn arm
    reviewer = _rows("reviewer", {"wrong": 20})
    summary = run.summarise(drawn + reviewer)
    assert summary["by_arm"]["all"]["verdict"]["proposal"] == run.ADOPT
    assert summary["decision"].startswith("not adopt: on the drawn arm alone")
    assert run.summarise(_rows("drawn", {"wrong": 12, "the law": 1}) + reviewer)["decision"] == run.ADOPT


def test_the_final_run_refuses_unless_every_frozen_file_and_the_laws_are_the_ones_pinned(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    run = _runner()
    monkeypatch.setattr(run, "DIGEST", tmp_path / "DIGEST-NO-SWITCH.json")
    monkeypatch.setattr(run, "LAWS_DIGEST", tmp_path / "DIGEST-NO-SWITCH-LAWS.json")
    monkeypatch.setattr(run, "REVIEWER_LAWS", tmp_path / "laws.json")
    with pytest.raises(SystemExit, match="not frozen"):
        run.seed_for("final")
    pinned = run.frozen_digests()
    run.DIGEST.write_text(json.dumps({"sha256": {**pinned, run.PLAN_FILE: "0" * 64}}))
    with pytest.raises(SystemExit, match="differ"):
        run.seed_for("final")
    run.DIGEST.write_text(json.dumps({"sha256": pinned}))
    with pytest.raises(SystemExit, match="not pinned"):
        run.seed_for("final")
    run.REVIEWER_LAWS.write_text(json.dumps({"laws": [{"text": "x0 + 1", "inputs": 1}] * 20}))
    run.LAWS_DIGEST.write_text(json.dumps({"sha256": {run.LAWS_FILE: "0" * 64}}))
    with pytest.raises(SystemExit, match="not the ones pinned"):
        run.seed_for("final")
    run.LAWS_DIGEST.write_text(json.dumps({"sha256": {run.LAWS_FILE: run._digest(run.REVIEWER_LAWS)}}))
    assert run.seed_for("final") == int(pinned[run.PLAN_FILE][:15], 16)                  # the seed is the frozen plan's
    assert len(run.reviewer_laws()) == 20


@pytest.mark.parametrize("laws, why", [
    ([{"text": "x0 + 1", "inputs": 1}] * 19, "allows 20 to 60"),
    ([{"text": "x0 + 1", "inputs": 1}] * 61, "allows 20 to 60"),
    ([{"text": "x0 + x4", "inputs": 5}] * 20, "inputs"),
    ([{"text": "x0 + x1", "inputs": 1}] * 20, "uses"),
])
def test_reviewer_laws_outside_what_the_plan_allows_stop_the_run(laws: list[dict[str, Any]], why: str, tmp_path: Any,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    run = _runner()
    monkeypatch.setattr(run, "REVIEWER_LAWS", tmp_path / "laws.json")
    run.REVIEWER_LAWS.write_text(json.dumps({"laws": laws}))
    with pytest.raises(SystemExit, match=why):
        run.reviewer_laws()


def test_the_rehearsal_s_laws_are_known_so_a_drawn_law_among_them_is_marked() -> None:
    run = _runner()
    rehearsed = run.rehearsed_laws()
    assert 100 < len(rehearsed) <= run.DRAWN
    rows = [{"arm": "drawn", "switched": False, "in_rehearsal": True, "outcomes": {"in_force": "nothing", "no_switch": "nothing"}}]
    assert run.summarise(rows)["drawn_laws_also_in_the_rehearsal"] == 1


def test_the_files_the_frozen_plan_pins_are_the_ones_pinned() -> None:
    # PREREG-NO-SWITCH-2026-11 was frozen on 30 November 2026. A frozen file is not edited; a change is a deviation,
    # recorded beside the result.
    import json

    run = _runner()
    pinned = json.loads(run.DIGEST.read_text(encoding="utf-8"))
    assert pinned["preregistration"] == run.TAG and pinned["sha256"] == run.frozen_digests()
