"""The precision route's advice and the one-input-at-a-time measurements (experimental, not in force)."""
from __future__ import annotations

import numpy as np
import sympy as sp

from apedp_dyn.discovery_l2 import precision_route as pr
from apedp_dyn.discovery_l2 import slice_measurement as sm


def _rows(noise: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 4.0, 300)
    clean = 2.5 * x ** 1.7
    return x, clean + noise * float(np.std(clean)) * rng.standard_normal(300)


def test_the_route_follows_the_rows_precision() -> None:
    assert pr.choose(*_rows(0.0)).route == "exact"
    assert pr.choose(*_rows(0.005)).route == "ranked"
    assert pr.choose(*_rows(0.1)).route == "search"


def test_a_given_precision_is_used_instead_of_the_estimate() -> None:
    x, y = _rows(0.0)
    spread = float(np.std(y))
    assert pr.choose(x, y, precision=0.5 * spread).route == "search"
    assert "given precision" in pr.choose(x, y, precision=0.5 * spread).reason


def test_rows_that_cannot_be_read_go_to_the_search() -> None:
    assert pr.choose(np.array([1.0, 2.0]), np.array([3.0, 3.0])).route == "search"
    assert pr.noise_share(np.arange(10.0), np.full(10, 2.0)) == float("inf")


def test_the_shares_are_ordered() -> None:
    assert 0 < pr.EXACT_SHARE < pr.RANKED_SHARE < 1
    assert pr.ROUTES == ("exact", "ranked", "search")


def test_slice_plan_varies_one_input_and_holds_the_rest() -> None:
    box = {"a": (1.0, 3.0), "b": (0.5, 2.5)}
    plan = sm.slice_plan(box, base={"b": 1.0}, rows=50)
    assert [s.variable for s in plan] == ["a", "b"]
    first, second = plan
    assert np.all(first.points[:, 1] == 1.0) and np.ptp(first.points[:, 0]) > 1.5
    assert np.all(second.points[:, 0] == 2.0) and np.ptp(second.points[:, 1]) > 1.5


def test_slices_name_each_inputs_family() -> None:
    box = {"a": (0.5, 4.0), "b": (0.0, 3.0)}

    def measure(points: np.ndarray) -> np.ndarray:
        return 1.5 * points[:, 0] ** 2.2 * np.exp(-0.7 * points[:, 1])

    readings = sm.read_slices(measure, sm.slice_plan(box, rows=120))
    a = sp.Symbol("a")
    along = np.linspace(0.5, 4.0, 40)
    first_a = sp.lambdify(a, sp.sympify(readings["a"][0]["formula"], locals={"a": a}), "numpy")(along)
    assert readings["a"][0]["exact"]
    assert np.allclose(first_a, 1.5 * along ** 2.2 * np.exp(-0.7 * 1.5), rtol=1e-6)    # b held at the box's centre
    assert readings["b"][0]["exact"] and readings["b"][0]["class"] in ("first order", "constant coefficients")
    text = sm.describe(readings)
    assert text.count("exactly") == 2 and "others held fixed" in text


def test_a_measured_line_becomes_a_table() -> None:
    line = sm.slice_plan({"a": (0.0, 1.0), "b": (2.0, 3.0)}, rows=10)[0]
    frame = sm.as_frame(line, np.arange(10.0))
    assert list(frame.columns) == ["a", "b", "target"] and len(frame) == 10
