from fractions import Fraction

import pytest

from apedp_dyn.nexus_hardware_r11 import (
    verify_dense_mass,
    verify_intervals,
    verify_linear_optimum,
    verify_schedule,
)


def test_partitions_and_linear():
    assert verify_intervals(13, 3, [(0, 0, 5), (1, 5, 9), (2, 9, 13)])["large_count"] == 1
    with pytest.raises(ValueError):
        verify_intervals(13, 3, [(0, 0, 4)])
    e = [(2, 0), (2, 1), (0, 3), (1, 3)]
    assert verify_schedule(4, e, [[(2, 0)], [(2, 1), (0, 3)], [(1, 3)]])
    with pytest.raises(ValueError):
        verify_schedule(4, e, [[(2, 0)], [(0, 3)], [(1, 3)], [(2, 1)]])
    assert verify_linear_optimum(2, ((0, 1), (1, 0)), (1, 3), [[(0, 1)]], 1, 1)


def test_mass_and_forgery():
    loc = [[(1, Fraction(1, 4)), (2, Fraction(1, 4))]]
    q = [[(0, 8), (1, 4), (2, 4)]]
    c = {"retained_mass": "1", "success_lower": "3/4", "failure_upper": "1/4"}
    assert verify_dense_mass(loc, 1, [0], q, [0, 0], 16, c) == c
    with pytest.raises(ValueError):
        verify_dense_mass(loc, 1, [0], [[(0, 16)]], [0, 0], 16, c)
    with pytest.raises(ValueError):
        verify_dense_mass(loc, 1, [0], q, [0, 0], 16, {**c, "failure_upper": "0"})
