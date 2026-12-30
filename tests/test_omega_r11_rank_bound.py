import pytest

from apedp_dyn.omega_r11_rank_bound import verify_nonsingular_six


def _mul(a, b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        a <<= 1
        if a & 64:
            a ^= 67
        b >>= 1
    return v


def test_gf64_lower_bound_and_invalid_tensor():
    t = [[_mul(1 << i, 1 << j) for j in range(6)] for i in range(6)]
    r = verify_nonsingular_six(t)
    assert r["rank_lower_bound"] == 15 and r["nonzero_left_maps_verified"] == 63
    assert r["length_14_radius_3_required"] == 30080
    assert r["residual_length_8_radius_1_required"] == 288
    t[0] = [0] * 6
    with pytest.raises(ValueError):
        verify_nonsingular_six(t)
    with pytest.raises(ValueError):
        verify_nonsingular_six([[False] * 6] * 6)
