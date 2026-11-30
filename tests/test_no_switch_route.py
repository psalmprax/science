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
