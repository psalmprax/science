import pytest

from apedp_dyn.nexus_qec_r10_hardware import verify, verify_bridge, verify_css


def test_exact_bound():
    a = [{"p": "1/10", "count": 2, "bad_mass": "1/10"}]
    c = {
        "locations": 2,
        "total_probability": "1/5",
        "bad_single_mass": "1/10",
        "pair_union": "1/100",
        "upper": "11/100",
    }
    assert verify(a, c) == c
    with pytest.raises(ValueError):
        verify(a, dict(c, upper="0"))
    assert verify_bridge([0, 1, 2], [(0, 1), (1, 2), (0, 1), (1, 2)])
    assert verify_css(7, [85, 102, 120], [85, 102, 120], 1, 3, 3)
