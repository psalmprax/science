from copy import deepcopy

import pytest

from apedp_dyn.axiom_ir_schedule import verify_schedule


def test_replay_and_negative_controls():
    jobs = [
        {
            "wires": [0, 1],
            "reference": [["CX", 0, 1]],
            "choices": [
                {"gates": [["CX", 0, 2], ["CX", 2, 1], ["CX", 0, 2]], "scratch": 1, "starts": [0]}
            ],
        }
    ]
    result = {
        "placements": [{"choice": 0, "start": 0, "slots": [0]}],
        "stream": [["CX", 0, 2], ["CX", 2, 1], ["CX", 0, 2]],
        "metrics": {"width": 3, "scratch": 1, "gates": 3, "toffoli": 0, "duration": 3},
    }
    assert verify_schedule(jobs, 2, 1, result)["status"] == "EXACT_CLEAN_SCHEDULE"
    for op in ("dirty", "phase", "reset", "alias"):
        bad = deepcopy(jobs)
        gates = bad[0]["choices"][0]["gates"]
        if op == "dirty":
            gates.pop()
        if op == "phase":
            gates.append(["Z", 0])
        if op == "reset":
            gates.append(["HMR", 0])
        if op == "alias":
            gates[0] = ["CX", 0, 0]
        with pytest.raises(ValueError):
            verify_schedule(bad, 2, 1, result)
