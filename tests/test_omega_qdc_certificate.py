import pytest

from apedp_dyn.omega_qdc_certificate import extract_boolean, verify_boolean, verify_topology


def test_exact_arbitrary_targets_and_phase():
    t = [8, 8]
    g = [("CX", 2, 3), ("CCX", 0, 1, 2), ("CX", 2, 3)]
    p = verify_boolean(2, t, False, 4, g)
    assert p["arbitrary_target_assignments"] == 4
    assert extract_boolean(2, 2, False, 4, g) == t
    for broken in (g[:-1], [*g, ("Z", 0)], [*g, ("X", 2)], [*g, ("CCX", 0, 2, 3)]):
        with pytest.raises(ValueError):
            verify_boolean(2, t, False, 4, broken)


def test_graph_fail_closed():
    with pytest.raises(ValueError):
        verify_topology(4, [("CCX", 0, 1, 3)], [(0, 1), (1, 2), (2, 3)], [0, 1, 2, 3])
    with pytest.raises(ValueError):
        verify_topology(2, [("CX", 0, 1)], [(0, 1)], [0, 0])


def test_exhaustive_dirty_control_fallback():
    a = ("CCX", 0, 1, 4)
    b = ("CCX", 4, 2, 3)
    f = 128
    p = verify_boolean(3, [f, 0], False, 5, [a, b, a, b])
    assert p["method"] == "exhaustive-input-and-target-bitsets"
    with pytest.raises(ValueError):
        verify_boolean(3, [f, 0], False, 5, [a, b, a])
