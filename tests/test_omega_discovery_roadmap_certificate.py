from fractions import Fraction

import pytest

from apedp_dyn.omega_discovery_roadmap_certificate import (
    verify_css,
    verify_observations,
    verify_program,
)


def test_independent_exact_expression_referee():
    p = [((1, 1), Fraction(2)), ((1, 0), Fraction(1))]
    a = ("*", ("x", 0), ("+", ("*", ("c", 2), ("x", 1)), ("c", 1)))
    assert verify_program(p, a, 2)["status"] == "EXACT_POLYNOMIAL_NORMAL_FORM"
    with pytest.raises(ValueError):
        verify_program(p, ("c", 1), 2)
    with pytest.raises(ValueError):
        verify_program([], ("c", ""), 2)
    with pytest.raises(ValueError):
        verify_program([], ("c", 0.0), 2)
    assert verify_observations(p, [(2, 3)], [14])["errors"] == 0
    assert verify_observations(p, [(2, 3)], [15])["errors"] == 1
    assert verify_observations([], [(2, 3)], [0])["errors"] == 0
    with pytest.raises(ValueError):
        verify_observations(p, [(2.0, 3)], [14])


def test_css_min_distance_and_invalid_checks():
    h = [15, 51, 85]
    r = verify_css(7, h, h)
    assert (r["n"], r["k"], r["distance"]) == (7, 1, 3)
    with pytest.raises(ValueError):
        verify_css(7, [1], [1])
    with pytest.raises(ValueError):
        verify_css(7, [1, 1], [2])
