import pytest

from apedp_dyn.omega_qdc_angle import verify_rz
from apedp_dyn.omega_qdc_hardware import verify_schedule as verify_hw
from apedp_dyn.omega_qdc_measurement import (
    check_dirty,
    mandatory_live,
    verify_instrument,
    verify_schedule,
)
from apedp_dyn.omega_qdc_qec import verify_code, verify_graph_encoder


def test_branchwise_phase_and_dirty_correction():
    s = [("CCX", 0, 1, 2), ("HMR", 2, 5), ("IF", 5, "CZ", 0, 1)]
    assert (
        verify_instrument(2, 3, s, 2, [("RANDOM", 5)])["status"] == "EXACT_BRANCHWISE_KRAUS_COLUMNS"
    )
    with pytest.raises(ValueError):
        verify_instrument(2, 3, s[:-1], 2, [("RANDOM", 5)])
    r = check_dirty([(33, (2, 1), None, None), (80, (1,), 5, None)], 2)
    assert r["status"] == "EXACT_DIRTY_WITH_BRANCH_PHASE_CORRECTION" and r["correction_bits"] == [5]
    assert check_dirty([(33, (2, 1), None, None)], 2)["status"] == "VALUE_RESTORATION_NOT_PROVED"
    assert check_dirty([(80, (2,), 0, None)], 2)["status"] == "BORROWED_WIRE_MEASURED"


def test_schedule_scope_dependencies_and_lower_bound():
    events = [
        (33, (0, 1), None, None),
        (33, (1, 2), None, None),
        (33, (2, 1), None, None),
        (17, (3,), None, None),
    ]
    assert verify_schedule(events, [3, 0, 1, 2])
    with pytest.raises(ValueError):
        verify_schedule(events, [1, 0, 2, 3])
    assert mandatory_live(events, [(1, 0, 2), (2, 1, 2)], 1)["forced_count"] == 2
    b = [(129, (), None, 4), (17, (0,), None, None), (1, (), None, None), (17, (1,), None, None)]
    with pytest.raises(ValueError):
        verify_schedule(b, [0, 3, 2, 1])


def test_rational_angle_global_phase_and_bound():
    # Rz(pi/2)=exp(-i*pi/4) S exactly.
    assert verify_rz(1, 2, [("S", 0), ("G7",)], epsilon_ppb=1)["error_upper_ppb"] <= 1
    with pytest.raises(ValueError):
        verify_rz(1, 2, [("S", 0)], epsilon_ppb=100)
    with pytest.raises(ValueError):
        verify_rz(1, 0, [])


def test_code_distance_and_signed_encoder_traps():
    # A two-generator anticommuting pair.
    with pytest.raises(ValueError):
        verify_code(5, [1, 1 << 5])
    # Graph code from a fixed graph, verify logical sign with independent check.
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 3), (3, 4)]
    checks = [867, 356, 712, 401]
    word = 19
    g = (
        [("CX", 0, 1), ("CX", 0, 4)]
        + [("H", i) for i in range(5)]
        + [("CZ", a, b) for a, b in edges]
    )
    assert verify_graph_encoder(5, edges, word, checks, 0, g)["distance"] == 3
    with pytest.raises(ValueError):
        verify_graph_encoder(5, edges, word, checks, 0, [("Z", 0), *g])


def test_hardware_rejects_bad_factory_and_nonedge():
    p = {
        "edges": [(0, 1)],
        "durations": {"T": 3, "CX": 2},
        "factories": 1,
        "factory_period": 4,
        "factory_location_cost": 20,
        "factory_patches": 10,
        "physical_error_ppm": 1000,
        "threshold_ppm": 10000,
        "risk_ppb": 100000,
        "max_distance": 31,
    }
    r = [
        {"gate": 0, "start": 4, "end": 7, "factory": 0},
        {"gate": 1, "start": 5, "end": 8, "factory": 0},
    ]
    with pytest.raises(ValueError):
        verify_hw(2, [("T", 0), ("T", 1)], p, r)
