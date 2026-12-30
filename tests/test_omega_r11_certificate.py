import pytest

from apedp_dyn.omega_r11_certificate import (
    css_failure_polynomial,
    failure_probability,
    independent_loss,
    verify_chain,
)


def test_chain_and_malformed():
    assert verify_chain(5, [(0, 0), (1, 1), (2, 0)])["multiplications"] == 3
    for bad in ([(0, 1)], [(0, 0)], [(0, 0), (0, 0)], [(False, 0)]):
        with pytest.raises(ValueError):
            verify_chain(5, bad)


def test_steane_exact_decoding():
    h = [15, 51, 85]
    r = css_failure_polynomial(7, h, h)
    assert (
        r["distance"] == 3
        and r["x_failure_counts"][:2] == [0, 0]
        and r["x_failure_counts"] == r["z_failure_counts"]
    )
    assert 0 < failure_probability(r["x_failure_counts"], 0.01) < 0.01
    with pytest.raises(ValueError):
        css_failure_polynomial(7, [1], [1])
    with pytest.raises(ValueError):
        independent_loss([1], [float("nan")])
