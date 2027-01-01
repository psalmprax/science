import pytest

from apedp_dyn.nexus_hardware_r13 import verify_block, verify_factors


def test_independent_dirty_replay():
    assert verify_block(3, [(0, 2)], [(0, 1), (1, 2), (0, 1), (1, 2)], [(0, 1), (1, 2)])
    with pytest.raises(ValueError):
        verify_block(3, [(0, 2)], [(0, 1), (1, 2)], [(0, 1), (1, 2)])
    with pytest.raises(ValueError):
        verify_block(3, [(0, 2)], [(0, 2)], [(0, 1), (1, 2)])


def test_factor_witness():
    d = {
        "n": 1,
        "sx": [],
        "sz": [],
        "factors": [
            {"kind": "single", "axis": 0, "n": 4, "mask": 4},
            {"kind": "bell", "n": 3, "mask": 3},
        ],
    }
    assert verify_factors(4, [3, 4], [3], d)
    with pytest.raises(ValueError):
        verify_factors(4, [3, 4], [3], dict(d, n=2))
