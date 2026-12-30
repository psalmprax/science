import pytest

from apedp_dyn.omega_adelic_arithmetic import (
    check_places,
    lattice_flag,
    rank_obstruction,
    verify_support,
    verify_witt,
)
from apedp_dyn.omega_adelic_projection import verify as projection
from apedp_dyn.omega_adelic_trace import network, verify
from apedp_dyn.omega_qdc_scalable import inverse


def test_bound_and_lattice():
    assert check_places(12, 5, {2: 2, 3: 1, 5: -1})["multiplicative_height"] == 12
    with pytest.raises(ValueError):
        check_places(12, 5, {2: 2, 3: 1})
    assert lattice_flag([[2, 1], [0, 6]], [2, 3])["local_indices"] == [[1, 0], [2, 1]]
    assert rank_obstruction([[1, 2], [2, 4]], [[1, 2], [2, 4]], 2, 10)["rank_upper"] == 1
    with pytest.raises(ValueError):
        rank_obstruction([[1, 3], [2, 4]], [[1, 2], [2, 4]], 2, 10)


def test_witt_and_support():
    verify_witt([1, 0], [1, 0], 2, "add", [2, -1])
    with pytest.raises(ValueError):
        verify_witt([1, 0], [1, 0], 2, "add", [2, 0])
    verify_support(11, [2, 1, 7, 0], 2, {"locator": [1, 3, 2], "support": [[1, 3], [2, 5]]})
    with pytest.raises(ValueError):
        verify_support(11, [2, 1, 7, 0], 2, {"locator": [1, 3, 2], "support": [[1, 3], [2, 4]]})


def test_trace_global_phase_and_order():
    a = [("H", 0), ("T", 0), ("CX", 0, 1), ("Y", 1)]
    c, _h, _f = network(2, tuple(a) + inverse(a))
    verify(2, a, a, list(range(c)))
    with pytest.raises(ValueError):
        verify(2, a, [*a, ("G4",)], list(range(c)))
    with pytest.raises(ValueError):
        verify(2, a, a, [0] * c)


def test_checkpoint_nonlinear():
    ev = [(49, (0, 1, 840), None, None), (16, (840,), None, None)]
    clean = {0: [840]}
    assert projection(ev, clean, {1: {840: [[0, 1]]}})["relations"] == 1
    with pytest.raises(ValueError):
        projection(ev, clean, {1: {840: [[0], [1]]}})
    with pytest.raises(ValueError):
        projection(ev, {}, {1: {840: [[0, 1]]}})
