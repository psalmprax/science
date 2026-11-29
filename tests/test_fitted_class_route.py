"""The route for tables with three repairs to how a law is chosen from a class and vouched for (experimental, not in force)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sympy as sp

from apedp_dyn.discovery_l2 import fitted_class_route as fc
from apedp_dyn.discovery_l2 import refined_search, vouched_route_v2, vouching_v2, wider_rows
from apedp_dyn.proposers.fit_guard import FitGuardProposer
from apedp_dyn.proposers.path_fit_screen import PathFitScreen
from apedp_dyn.proposers.portfolio import FixedFormulasProposer

RNG = np.random.default_rng(0)
X = {"x": RNG.uniform(1.0, 5.0, 400)}
Y = 2.0 * X["x"] + 1.0 + 0.01 * RNG.standard_normal(400)
POOL = RNG.uniform(1.0, 5.0, (60, 1))
WRONG, CURVED, RIGHT, LONGER = "0.55*x**2", "1.9*x**1.1", "2.0*x + 1.0", "2.0*x + 1.0 + 1.0e-9*x**3"
TIED = "7.0*x + 7.0"            # a search's text with one constant in both places: far from the rows as it stands
BARE = "x + 1"                  # a law of the first pass: no constants, so as text it misses the rows by a factor


def _is_the_line(text: str | None) -> bool:
    """A law of the form a*x + b with a near 2 and b near 1: the line as fitted, whatever its digits."""
    if not text:
        return False
    x = sp.Symbol("x")
    try:
        poly = sp.Poly(sp.sympify(text), x)
    except sp.PolynomialError:
        return False
    return poly.degree() == 1 and abs(float(poly.coeff_monomial(x)) - 2.0) < 0.02 and abs(float(poly.coeff_monomial(1)) - 1.0) < 0.05


def _written(text: str, x: dict[str, np.ndarray] = X, y: np.ndarray = Y) -> str:
    return str(refined_search.confirmed_and_pruned(text, list(x), np.column_stack(list(x.values())), y, "relative")[0])


def _record(*, action: str = "widen_search", taken: str | None = None, rejected: str | None = WRONG, verdict: str = "equivalent_class",
            route: str = "refined", survivor: str = WRONG, equivalent: tuple[str, ...] = (LONGER, CURVED, RIGHT),
            x: dict[str, np.ndarray] = X, y: np.ndarray = Y) -> dict[str, Any]:
    """A record of the frozen route: a reading that ended at the residual check, or (with ``taken``) one that reported a law."""
    contrast = SimpleNamespace(verdict=verdict, survivor=survivor, equivalent=list(equivalent))
    path = SimpleNamespace(action=action, law=taken, rejected_law=None if taken else rejected, contrast=contrast,
                           candidates=[{"formula": law} for law in dict.fromkeys([survivor, *equivalent])])
    law = _written(taken, x, y) if taken else None
    return {"route": route, "main_search": path, "refined": SimpleNamespace(path=path, units={}), "law": law, "reported": bool(taken),
            "action": "equivalent_class" if taken else action, "tentative_law": None, "law_as_confirmed": law}


@pytest.fixture
def vouched(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str]]]:
    """The last checks vouch for whatever they are handed, and say what that was."""
    seen: list[tuple[str, list[str]]] = []

    def vouch(law: str, others: Any, names: Any, X_: Any, y: Any, more: Any = None, **_: Any) -> Any:
        seen.append((law, list(others)))
        return vouching_v2.Vouched(law, "")

    monkeypatch.setattr(fc.vouching_v2, "vouch", vouch)
    return seen


def _repaired(record: dict[str, Any], x: dict[str, np.ndarray] = X, y: np.ndarray = Y, pool: np.ndarray = POOL, *,
              searched: bool = True) -> dict[str, Any]:
    return fc.checked(record, x, y, pool, searched=searched)


# ----------------------------------------------------------------------------- repair 1: the rivals, fitted
def test_the_last_checks_are_handed_every_other_law_of_the_class_each_fitted(vouched: list[tuple[str, list[str]]]) -> None:
    """The route in force hands over the equivalents as the searches wrote them, and not the survivor."""
    record = _record(taken=RIGHT, survivor=TIED, equivalent=(RIGHT, BARE, CURVED))     # a shorter law taken in the survivor's place
    out = _repaired(record)
    law, rivals = vouched[0]
    assert law == record["law"] and _is_the_line(law)
    assert _written(TIED) == _written(BARE) and _is_the_line(_written(BARE))           # two texts of one law are one law once fitted
    assert rivals == [_written(TIED), _written(CURVED)]
    assert RIGHT not in rivals and BARE not in rivals and TIED not in rivals          # no law's own unfitted text is among them
    state = out["vouching"]
    assert state["applied"] and state["version"] == "second" and state["rivals"] == fc.RIVALS
    assert state["class"] == 4 and state["rivals_fitted"] == len(rivals) and state["rivals_unfittable"] == 0
    assert out["reported"] is True and out["law"] == record["law"] and out["class_repairs"]["applied"] is True

    seen: list[list[str]] = []

    def in_force(law_: str, others: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(list(others))
        return vouching_v2.Vouched(law_, "")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vouched_route_v2.vouching_v2, "vouch", in_force)
        vouched_route_v2._checked(record, X, Y, POOL)
    assert seen == [[RIGHT, BARE, CURVED]]            # the taken law's own text, two unfitted texts, and no survivor


def test_a_rival_that_cannot_be_fitted_is_passed_over_and_counted(vouched: list[tuple[str, list[str]]]) -> None:
    out = _repaired(_record(taken=RIGHT, survivor=RIGHT, equivalent=("log(x - 9)", CURVED)))
    assert vouched[0][1] == [_written(CURVED)]
    assert out["vouching"]["rivals_fitted"] == 1 and out["vouching"]["rivals_unfittable"] == 1


def test_where_there_was_no_class_the_law_stands_alone_as_in_the_route_in_force(vouched: list[tuple[str, list[str]]]) -> None:
    unique = _record(taken=RIGHT, survivor=RIGHT, equivalent=(), verdict="unique")
    assert _repaired(unique)["vouching"]["class"] == 0 and vouched[-1][1] == []
    exact = _record(taken=RIGHT)
    exact["main_search"].contrast = None                       # an exact fit confirmed on fresh rows: the path keeps no contrast
    assert _repaired(exact)["reported"] is True and vouched[-1][1] == []


def test_a_first_pass_rival_that_fits_as_well_now_speaks_against_the_law() -> None:
    """Rows on [1, 2] at 1 % noise cannot tell the line from a power law once the power law is fitted; over the pool they part."""
    rng = np.random.default_rng(0)
    x = {"x": rng.uniform(1.0, 2.0, 400)}
    y = (2.0 * x["x"] + 1.0) * (1 + 0.01 * rng.standard_normal(400))
    pool = rng.uniform(1.0, 5.0, (200, 1))
    record = _record(taken=RIGHT, survivor="x**1.1 + 1", equivalent=(RIGHT,), x=x, y=y)
    in_force = vouched_route_v2._checked(record, x, y, pool)
    assert in_force["reported"] is True and in_force["vouching"]["refused"] == 0       # its only rival was its own text
    repaired = _repaired(record, x, y, pool)
    assert repaired["reported"] is False and repaired["law"] is None and repaired["tentative_law"] == record["law"]
    assert "differ by more than the accuracy claimed" in repaired["tentative_reason"]
    assert repaired["tentative_reason"].startswith(vouched_route_v2.NOT_VOUCHED)
    # a rival that does not fit the rows as well changes nothing
    other = _record(taken=RIGHT, survivor="x**2 + x", equivalent=(RIGHT,), x=x, y=y)
    assert _repaired(other, x, y, pool)["reported"] is True


def test_a_law_the_checks_put_in_another_s_place_has_to_pass_the_residual_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def to(other: str) -> Any:
        return lambda *a, **k: vouching_v2.Vouched(other, "another member of the class is reported: the first failed a test", True)

    record = _record(taken=RIGHT, survivor=RIGHT, equivalent=(WRONG, LONGER))
    monkeypatch.setattr(fc.vouching_v2, "vouch", to(_written(WRONG)))              # a parabola through the origin for a line
    held = _repaired(record)
    assert held["reported"] is False and held["tentative_law"] == record["law"] and fc.SWITCHED_FAILS in held["tentative_reason"]
    assert held["vouching"]["switched"] is True
    monkeypatch.setattr(fc.vouching_v2, "vouch", to(_written(LONGER)))             # a law whose residuals are clean
    moved = _repaired(record)
    assert moved["reported"] is True and moved["law"] == _written(LONGER) and moved["law_as_confirmed"] == moved["law"]


def test_checks_that_crash_vouch_for_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(*_: Any, **__: Any) -> Any:
        raise FloatingPointError("singular")

    monkeypatch.setattr(fc.vouching_v2, "vouch", crash)
    out = _repaired(_record(taken=RIGHT, survivor=RIGHT, equivalent=(CURVED,)))
    assert out["reported"] is False and "the checks failed: FloatingPointError" in out["tentative_reason"]


# ----------------------------------------------------------------------------- repair 3: the class's next law
@pytest.mark.parametrize("change, why", [
    ({"action": "confirmed"}, "did not end at the residual check"), ({"rejected": None}, "did not end at the residual check"),
    ({"verdict": "unique"}, "not taken from a class"),
])
def test_a_reading_without_a_law_that_ended_any_other_way_is_left_as_it_is(change: dict[str, Any], why: str, vouched: list[Any]) -> None:
    record = _record(**change)
    out = _repaired(record)
    step = out["class_repairs"]["next_member"]
    assert step["applied"] is False and why in step["why_not"] and not vouched
    assert out["reported"] is False and out["law"] is None and out["vouching"]["why_not"] == "the route reported no law"
    unsearched = _repaired(_record(), searched=False)
    assert "no search stage" in unsearched["class_repairs"]["next_member"]["why_not"] and not vouched


def test_the_class_s_other_laws_are_tried_shortest_first_each_fitted(vouched: list[tuple[str, list[str]]]) -> None:
    out = _repaired(_record())
    step = out["class_repairs"]["next_member"]
    assert step["applied"] and step["class"] == 4 and step["rejected_first"] == WRONG
    # the power law is the shortest and fails the residual check; the line is next and passes; the longer line is not reached
    assert [t["residual_check"] for t in step["tried"]] == [False, True] and step["took"] == 2
    assert out["reported"] is True and _is_the_line(out["law"]) and out["action"] == "equivalent_class" and out["tentative_law"] is None
    law, rivals = vouched[0]
    assert _is_the_line(law) and law != RIGHT                              # the law goes to the checks as fitted
    assert rivals == list(dict.fromkeys([_written(WRONG), _written(LONGER), _written(CURVED)]))    # every other member, each fitted
    assert out["vouching"]["applied"] is True and "why_not" not in out["vouching"] and out["vouching"]["route_law"] == law


def test_a_member_is_fitted_before_it_is_checked_and_written_as_the_refined_path_writes_a_law(vouched: list[Any]) -> None:
    out = _repaired(_record(equivalent=(TIED,)))
    assert [t["residual_check"] for t in out["class_repairs"]["next_member"]["tried"]] == [True]
    assert out["reported"] is True and _is_the_line(out["law"]) and out["dropped_terms"] == []
    longer = _repaired(_record(equivalent=(LONGER,)))
    assert _is_the_line(longer["law"]) and longer["dropped_terms"] == ["x**3"]        # a term the rows do not notice is dropped


def test_a_law_the_last_checks_do_not_vouch_for_is_held_back_and_nothing_further_is_tried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fc.vouching_v2, "vouch", lambda *a, **k: vouching_v2.Vouched(None, "2 candidates passed every test"))
    out = _repaired(_record())
    assert out["reported"] is False and out["law"] is None and _is_the_line(out["tentative_law"])
    assert out["tentative_reason"].startswith(vouched_route_v2.NOT_VOUCHED) and len(out["class_repairs"]["next_member"]["tried"]) == 2


def test_a_class_with_no_law_of_clean_residuals_stays_without_a_law(vouched: list[Any]) -> None:
    out = _repaired(_record(equivalent=(CURVED, "0.5*x**3")))
    assert out["reported"] is False and out["law"] is None and out["action"] == "widen_search" and not vouched
    assert [t["residual_check"] for t in out["class_repairs"]["next_member"]["tried"]] == [False, False]
    unreadable = _repaired(_record(equivalent=("log(x - 9)",)))                       # not finite on these rows
    assert unreadable["class_repairs"]["next_member"]["tried"] == [{"residual_check": None}] and unreadable["reported"] is False


def test_the_real_last_checks_decide_when_they_are_not_stood_in_for() -> None:
    out = _repaired(_record(equivalent=(RIGHT,)))
    tried = out["class_repairs"]["next_member"]["tried"]
    assert tried[0]["residual_check"] is True and isinstance(tried[0]["vouched"], bool) and out["reported"] is tried[0]["vouched"]
    assert out["measured_range"]["state"] in ("inside", "outside", "unknown")


# ----------------------------------------------------------------------------- shapes, and the class rule beyond the table
def test_two_laws_have_one_shape_when_only_their_fitted_constants_differ() -> None:
    names = ["x", "t"]
    assert fc.shape("2.0*x + 1.0", names) == fc.shape("1.97*x + 1.04", names) == fc.shape("x + 1", names)
    assert fc.shape("3.0*exp(-0.5*t)", names) == fc.shape("2.9*exp(-0.52*t)", names)
    assert fc.shape("3.0*exp(-0.5*t)", names) != fc.shape("3.0*exp(-0.5*t) + 0.1", names)          # a term more is another shape
    assert fc.shape("x**1.1 + 1", names) == fc.shape("0.9*x**1.3 + 2.0", names) != fc.shape("x + 1", names)
    assert fc.shape("x*t", names) != fc.shape("x + t", names)
    assert fc.shape("2.0*(x + 1.0)", names) == fc.shape("2.0*x + 2.0", names)                       # read term by term
    assert fc.shape("not a law (", names) == "not a law ("                                           # what cannot be read is its own


def test_the_laws_that_passed_the_checks_are_counted_and_so_are_their_shapes() -> None:
    def done(*members: tuple[str, bool]) -> Any:
        return SimpleNamespace(members=[SimpleNamespace(law=law, refused=refused) for law, refused in members])

    assert fc.forms_that_passed(done(("2.0*x + 1.0", False), ("1.9*x + 1.2", False), ("1.8*x**1.1", False)), ["x"]) == (3, 2)
    assert fc.forms_that_passed(done(("2.0*x + 1.0", False), ("1.8*x**1.1", True)), ["x"]) == (1, 1)     # a refused law is not counted
    assert fc.forms_that_passed(done(("2.0*x + 1.0", True)), ["x"]) == (0, 0)
    out = _repaired(_record(taken=RIGHT, survivor=RIGHT, equivalent=(LONGER,)))
    assert out["vouching"]["passed"] >= 1 and 1 <= out["vouching"]["forms_passed"] <= out["vouching"]["passed"]


def test_rows_beyond_the_table_come_from_a_range_twice_as_wide_where_the_law_is_finite() -> None:
    dev = np.column_stack([X["x"]])
    low, high = wider_rows.wide_range(float(X["x"].min()), float(X["x"].max()))
    rows = fc.beyond_the_rows("2.0*x + 1.0", ["x"], dev, 0)
    assert rows is not None and rows.shape == (wider_rows.DRAWS, 1) and rows.min() >= low and rows.max() <= high
    assert rows.max() > X["x"].max() + 1.0 and rows.min() < X["x"].min() - 0.3                       # beyond the table on both sides
    part = fc.beyond_the_rows("log(6.0 - x)", ["x"], dev, 0)                                         # not a number from 6 on
    assert part is not None and wider_rows.WIDER_ROWS_MIN <= len(part) < wider_rows.DRAWS and part.max() < 6.0
    assert fc.beyond_the_rows("log(x - 6.9)", ["x"], dev, 0) is None                                 # a number on too few rows
    flat = np.column_stack([X["x"], np.ones(len(X["x"]))])
    assert fc.beyond_the_rows("2.0*x + c", ["x", "c"], flat, 0) is None                              # an input that does not vary
    assert np.array_equal(rows, fc.beyond_the_rows("2.0*x + 1.0", ["x"], dev, 0))                    # the same rows each time
    assert not np.array_equal(rows, fc.beyond_the_rows("2.0*x + 1.0", ["x"], dev, 1))


def test_with_wider_the_class_rule_is_given_rows_beyond_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[np.ndarray] = []

    def vouch(law: str, others: Any, names: Any, X_: Any, y: Any, more: Any = None, **_: Any) -> Any:
        seen.append(np.asarray(more))
        return vouching_v2.Vouched(law, "")

    monkeypatch.setattr(fc.vouching_v2, "vouch", vouch)
    record = _record(taken=RIGHT, survivor=RIGHT, equivalent=(CURVED,))
    plain = fc.checked(record, X, Y, POOL, searched=True)
    beyond = fc.checked(record, X, Y, POOL, searched=True, wider=True)
    assert seen[0].shape == POOL.shape and plain["vouching"]["compared_beyond_the_rows"] is None      # the pool, as in force
    assert seen[1].shape == (len(POOL) + wider_rows.DRAWS, 1) and np.array_equal(seen[1][: len(POOL)], POOL)
    assert beyond["vouching"]["compared_beyond_the_rows"] == wider_rows.DRAWS and seen[1].max() > POOL.max() + 1.0
    step = fc.checked(_record(equivalent=(RIGHT,)), X, Y, POOL, searched=True, wider=True)            # the next law of a class as well
    assert seen[2].shape == (len(POOL) + wider_rows.DRAWS, 1) and step["reported"] is True
    assert step["vouching"]["compared_beyond_the_rows"] == wider_rows.DRAWS


def test_two_laws_the_table_cannot_tell_apart_are_withheld_once_the_rule_looks_where_they_part() -> None:
    """The frozen checks, handed rows beyond the table: nothing of them is changed but where they compare."""
    names, dev = ["x"], np.column_stack([X["x"]])
    law = _written(RIGHT)
    rival = f"{law} + 4.88e-7*(x - 3.0)**11"                  # a tenth of the noise at most on [1, 5]; about 2 away at 7
    assert np.max(np.abs(4.88e-7 * (X["x"] - 3.0) ** 11)) < 0.0011
    done, reported, _reason = fc._vouch(law, [rival], names, dev, Y, POOL, dev, Y, 0)
    assert reported == law and done.record["apart"] == 0 and not any(m.refused for m in done.members)   # both passed every test
    rows = fc.beyond_the_rows(law, names, dev, 0)
    assert rows is not None
    done, reported, reason = fc._vouch(law, [rival], names, dev, Y, np.vstack([POOL, rows]), dev, Y, 0)
    assert reported is None and done.record["apart"] == 1
    assert reason == "2 candidates passed every test and differ by more than the accuracy claimed"


def test_the_route_in_force_can_be_read_with_its_class_rule_looking_beyond_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    real = fc.in_force_beyond_the_rows(_record(taken=RIGHT, survivor=RIGHT, equivalent=(CURVED,)), X, Y, POOL)
    assert real["vouching"]["applied"] is True and real["vouching"]["version"] == vouched_route_v2.SECOND
    assert "measured_range" in real and "class_repairs" not in real                                  # none of the three repairs
    pools: list[np.ndarray] = []

    def checked(record: Any, X_: Any, Y_: Any, pool: Any) -> dict[str, Any]:
        pools.append(np.asarray(pool))
        return {"seen": True}

    monkeypatch.setattr(fc.vouched_route_v2, "checked", checked)
    assert fc.in_force_beyond_the_rows(_record(taken=RIGHT), X, Y, POOL, seed=4) == {"seen": True}
    assert pools[0].shape == (len(POOL) + wider_rows.DRAWS, 1) and np.array_equal(pools[0][: len(POOL)], POOL)
    assert np.array_equal(pools[0][len(POOL):], fc.beyond_the_rows(_written(RIGHT), ["x"], np.column_stack([X["x"]]), 4))
    fc.in_force_beyond_the_rows(_record(), X, Y, POOL)                                               # no law: nothing to look beyond with
    assert pools[1].shape == POOL.shape


# ----------------------------------------------------------------------------- the repairs one by one, for a study
def _kinds_of_record() -> list[tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(0)
    x = {"x": rng.uniform(1.0, 2.0, 400)}
    y = (2.0 * x["x"] + 1.0) * (1 + 0.01 * rng.standard_normal(400))
    pool = rng.uniform(1.0, 5.0, (200, 1))
    return [(_record(taken=RIGHT, survivor="x**1.1 + 1", equivalent=(RIGHT,), x=x, y=y), x, y, pool),   # a rival that speaks once fitted
            (_record(taken=RIGHT, survivor=RIGHT, equivalent=(WRONG, LONGER, CURVED)), X, Y, POOL),       # a law reported from a class
            (_record(taken=WRONG, survivor=WRONG, equivalent=(RIGHT, LONGER)), X, Y, POOL),               # a law the checks will replace
            (_record(taken=RIGHT, survivor=RIGHT, equivalent=(), verdict="unique"), X, Y, POOL),          # a law that stands alone
            (_record(equivalent=(RIGHT,)), X, Y, POOL)]                                                   # a reading without a law


def test_with_both_repairs_off_the_last_step_is_the_route_in_force_s() -> None:
    names = {"in_force", "beyond", "next", "next_beyond", "fitted", "fitted_beyond", "fitted_next", "fitted_next_beyond", "plain",
             "plain_beyond"}
    switched = 0
    for record, x, y, pool in _kinds_of_record():
        got = fc.side_by_side(record, x, y, pool, searched=True)
        assert set(got) == names
        assert fc.same_report(got["plain"], got["in_force"]) and fc.same_report(got["plain_beyond"], got["beyond"])
        assert got["plain"]["vouching"].get("reason") == got["in_force"]["vouching"].get("reason")
        assert got["plain"]["vouching"].get("switched") == got["in_force"]["vouching"].get("switched")
        assert got["plain"]["class_repairs"]["fitted_rivals"] is False and got["plain"]["vouching"]["rivals"] == fc.RIVALS_AS_PROPOSED
        assert got["plain"]["class_repairs"]["beyond_the_rows"] is False and got["plain_beyond"]["class_repairs"]["beyond_the_rows"] is True
        assert got["plain"]["class_repairs"]["next_member"]["applied"] is False
        assert fc.same_report(got["fitted_next"], fc.checked(record, x, y, pool, searched=True))            # the three repairs as first built
        assert fc.same_report(got["fitted_next_beyond"], fc.checked(record, x, y, pool, searched=True, wider=True))
        assert "class_repairs" not in got["in_force"] and "class_repairs" not in got["beyond"]
        switched += bool(got["in_force"]["vouching"].get("switched"))
    assert switched == 1                                                              # the kinds include a law put in another's place
    assert not fc.same_report({"reported": True, "law": "x"}, {"reported": True, "law": "2*x"})
    assert not fc.same_report({"reported": False, "law": None, "tentative_law": "x"}, {"reported": False, "law": None})


def test_each_repair_can_be_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, list[str]]] = []

    def vouch(law: str, others: Any, names: Any, X_: Any, y: Any, more: Any = None, **_: Any) -> Any:
        seen.append((law, list(others)))
        return vouching_v2.Vouched(law, "")

    monkeypatch.setattr(fc.vouching_v2, "vouch", vouch)
    reported = _record(taken=RIGHT, survivor=TIED, equivalent=(RIGHT, BARE, CURVED))
    fc.checked(reported, X, Y, POOL, searched=True, fitted=False)
    assert seen[-1] == (reported["law"], [RIGHT, BARE, CURVED])                       # as the route in force hands them: no survivor
    fc.checked(reported, X, Y, POOL, searched=True)
    assert seen[-1] == (reported["law"], [_written(TIED), _written(CURVED)])          # fitted: two texts of the line are one law
    without = _record(equivalent=(RIGHT, CURVED))
    left = fc.checked(without, X, Y, POOL, searched=True, next_member=False)
    assert left["reported"] is False and left["class_repairs"]["next_member"] == {"applied": False, "tried": [], "why_not": "not asked for"}
    calls = len(seen)
    tried = fc.checked(without, X, Y, POOL, searched=True, fitted=False)             # the next law, its rivals as the searches wrote them
    assert len(seen) == calls + 1 and tried["reported"] is True and _is_the_line(tried["law"])
    assert seen[-1][1] == [WRONG, CURVED] and tried["vouching"]["rivals"] == fc.RIVALS_AS_PROPOSED


def test_only_with_fitted_rivals_must_a_law_put_in_the_route_s_law_s_place_pass_the_residual_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The route in force does not ask it, and with the repair off neither does this; a class's next law is always asked."""
    record = _record(taken=RIGHT, survivor=RIGHT, equivalent=(WRONG, LONGER))
    other = _written(WRONG)                                                            # a parabola through the origin for a line
    note = "another member of the class is reported: the first failed a test"
    monkeypatch.setattr(fc.vouching_v2, "vouch", lambda *a, **k: vouching_v2.Vouched(other, note, True))
    assert fc.checked(record, X, Y, POOL, searched=True, fitted=False)["law"] == other
    assert fc.checked(record, X, Y, POOL, searched=True)["reported"] is False
    step = fc.checked(_record(equivalent=(RIGHT,)), X, Y, POOL, searched=True, fitted=False)
    assert step["reported"] is False and fc.SWITCHED_FAILS in step["tentative_reason"]


def test_a_record_the_repairs_were_not_made_for_gets_the_route_in_force_s_last_step(monkeypatch: pytest.MonkeyPatch) -> None:
    other_route = _record(taken=RIGHT, route="main_search")
    out = fc.checked(other_route, X, Y, POOL, searched=True)
    assert out["class_repairs"]["applied"] is False and out["reported"] is True
    assert out["vouching"]["why_not"] == "the checks were measured behind the refined path only"
    monkeypatch.setenv(vouched_route_v2.ENVIRONMENT_VARIABLE, "off")
    off = fc.checked(_record(taken=RIGHT), X, Y, POOL, searched=True)
    assert off["class_repairs"]["applied"] is False and off["vouching"]["in_force"] is False


# ----------------------------------------------------------------------------- the route
def _table(noise: float = 0.01, seed: int = 0) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, Any]:
    rng = np.random.default_rng(seed)
    cols = rng.uniform(1.0, 5.0, (700, 2))
    y = 3.0 * cols[:, 0] * np.exp(-0.5 * cols[:, 1]) * (1 + noise * rng.standard_normal(700))
    return {"x0": cols[:400, 0], "x1": cols[:400, 1]}, y[:400], cols[400:], lambda rows: y[400:][rows]


def test_any_reading_the_repairs_were_not_made_for_is_the_route_in_force_s(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def in_force(X_: Any, Y_: Any, pool: Any, measure: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"route": kwargs.get("route_name") or "refined", "law": None}

    monkeypatch.setattr(fc.vouched_route_v2, "discover_law", in_force)
    x, y, pool, measure = _table()
    stage = FixedFormulasProposer(["x0"])
    assert fc.discover_law(x, y, pool, measure)["class_repairs"] == {"applied": False, "why_not": "no search stage"}
    assert "refined path only" in fc.discover_law(x, y, pool, measure, proposer=stage, route_name="main_search")["class_repairs"]["why_not"]
    for asked in ("first", "off"):
        monkeypatch.setenv(vouched_route_v2.ENVIRONMENT_VARIABLE, asked)
        assert "second version" in fc.discover_law(x, y, pool, measure, proposer=stage)["class_repairs"]["why_not"]
    assert len(calls) == 4 and calls[1]["proposer"] is stage and calls[1]["route_name"] == "main_search"   # handed on untouched


def test_the_frozen_path_is_called_once_with_the_screen_around_the_whole_stage(monkeypatch: pytest.MonkeyPatch, vouched: list[Any]) -> None:
    calls: list[dict[str, Any]] = []

    def path(X_: Any, Y_: Any, pool: Any, measure: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _record()

    monkeypatch.setattr(fc.default_route, "discover_law", path)
    stage = FixedFormulasProposer(["x"])
    units = {"x": {"m": 1}}
    out = fc.discover_law(X, Y, POOL, lambda rows: Y[:len(rows)], proposer=stage, units=units, target_units={"m": 1}, noise="absolute",
                          seed=3, search_id="s", domain="d")
    assert len(calls) == 1 and calls[0]["noise"] == "absolute" and calls[0]["seed"] == 3 and calls[0]["search_id"] == "s"
    screen = calls[0]["proposer"]
    assert isinstance(screen, PathFitScreen) and screen._noise == "absolute"
    assert calls[0]["units"] is None and calls[0]["target_units"] is None          # the reduction is inside the screen instead
    assert type(screen._inner).__name__ == "UnitsReducingProposer" and screen._inner._inner is stage
    assert _is_the_line(out["law"]) and out["fit_screen"] == {"proposed": 0, "dropped": [], "outside_the_allowlist": 0}
    plain = fc.discover_law(X, Y, POOL, lambda rows: Y[:len(rows)], proposer=stage)
    assert calls[1]["proposer"]._inner is stage and plain["class_repairs"]["applied"] is True
    assert plain["vouching"]["compared_beyond_the_rows"] is None
    beyond = fc.discover_law(X, Y, POOL, lambda rows: Y[:len(rows)], proposer=stage, wider=True)
    assert beyond["vouching"]["compared_beyond_the_rows"] == wider_rows.DRAWS and "wider" not in calls[2]     # the path is not told


def test_one_proposal_that_cannot_be_fitted_no_longer_ends_the_reading() -> None:
    x, y, pool, measure = _table()
    proposals = ["3.1*x0*exp(-0.48*x1)", "log(x0 - 5.0)"]
    with pytest.raises(np.linalg.LinAlgError):
        vouched_route_v2.discover_law(x, y, pool, measure, proposer=FixedFormulasProposer(proposals))
    out = fc.discover_law(x, y, pool, measure, proposer=FixedFormulasProposer(proposals))
    assert out["fit_screen"]["dropped"] == [{"formula": "log(x0 - 5.0)", "why": "its fit raises LinAlgError"}]
    assert out["reported"] is True and "exp" in out["law"] and out["class_repairs"]["applied"] is True


def test_with_units_the_screen_sees_the_formula_the_path_will_fit() -> None:
    """A proposal that is harmless in the dimensionless product ends the reading in the table's own columns; the earlier guard sat inside."""
    rng = np.random.default_rng(0)
    cols = {"x0": rng.integers(1, 6, 700).astype(float), "x1": rng.integers(1, 6, 700).astype(float), "x2": rng.uniform(1e-9, 5e-9, 700)}
    y = (cols["x1"] / cols["x2"]) * (1.0 + 0.5 * cols["x0"] / cols["x1"]) * (1 + 0.01 * rng.standard_normal(700))
    x = {name: values[:400] for name, values in cols.items()}
    pool = np.column_stack([values[400:] for values in cols.values()])
    units, target_units = {"x0": {"m": 1}, "x1": {"m": 1}, "x2": {"s": 1}}, {"m": 1, "s": -1}

    def read(route: Any, proposals: list[str]) -> dict[str, Any]:
        stage = FitGuardProposer(FixedFormulasProposer(proposals), target_col="__target__")     # the guard of 20 November, where it sits
        return route(x, y[:400], pool, lambda rows: y[400:][rows], proposer=stage, units=units, target_units=target_units)

    harmless = ["1.0 + 0.5*p0", "exp(0.3*p0)"]
    before, after = read(vouched_route_v2.discover_law, harmless), read(fc.discover_law, harmless)
    # nothing to drop: the stage the path asks is the same, and so is everything it does with it
    assert after["fit_screen"]["dropped"] == [] and after["units"] == before["units"] and before["units"]["reduced"] is True
    assert after["refined"].units == before["refined"].units
    assert after["main_search"].candidates == before["main_search"].candidates and after["action"] == before["action"]
    assert after["proposer_failures"] == before["proposer_failures"] == []
    vanishing = ["1.0 + 0.5*p0", "log(p0)"]                  # zero wherever the two lengths are equal, with a target of order 1e9
    with pytest.raises(np.linalg.LinAlgError):
        read(vouched_route_v2.discover_law, vanishing)
    out = read(fc.discover_law, vanishing)
    assert [d["why"] for d in out["fit_screen"]["dropped"]] == ["its fit raises LinAlgError"]
    assert "log(x0/x1)" in out["fit_screen"]["dropped"][0]["formula"]
    assert out["main_search"].candidates == [c for c in before["main_search"].candidates if "exp" not in c["formula"]]
