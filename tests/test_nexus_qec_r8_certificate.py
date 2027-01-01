"""Adversarial checks for the independent nonbacktracking proof verifier."""

import hashlib
import json
from pathlib import Path

import pytest

from apedp_dyn.nexus_qec_r8_certificate import verify_profile


def test_profile_arithmetic_and_mutation(tmp_path: Path) -> None:
    q = tmp_path / "quotient.txt"
    v = tmp_path / "vector.json"
    r = tmp_path / "receipt.json"
    # Synthetic three class chain: .1 * .2 * .3 = .006; class 2 terminal.
    q.write_text(
        "4 3 2 17 3 300000000 100000000 3 3\n"
        "0 100000000 2 1\n1 1 200000000\n"
        "0 0 2 1\n1 2 300000000\n"
        "1 0 2 1\n0\n"
    )
    v.write_text(json.dumps({"scale": "100", "values": ["6", "30", "100"]}))
    receipt = {
        "distance": 3,
        "basis": "x",
        "vertices": 4,
        "edges": 3,
        "projected_detectors": 2,
        "physical_qubits": 17,
        "shortest_path": 3,
        "row_norm": 300000000,
        "initial_weight": 100000000,
        "classes": 3,
        "profiles": 3,
        "quotient_sha256": hashlib.sha256(q.read_bytes()).hexdigest(),
        "vector_sha256": hashlib.sha256(v.read_bytes()).hexdigest(),
        "per_memory_upper": "3/500",
        "union_10M": "1",
    }
    r.write_text(json.dumps(receipt))
    assert verify_profile(q, v, r)["passed"] is True
    v.write_text(json.dumps({"scale": "100", "values": ["5", "30", "100"]}))
    receipt["vector_sha256"] = hashlib.sha256(v.read_bytes()).hexdigest()
    r.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="negative certificate slack"):
        verify_profile(q, v, r)
