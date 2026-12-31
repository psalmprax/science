"""Audit-only replay of archived R6 rational bounds for two terminal bases.

The six source receipts are frozen test vectors. This checks aggregation and
arithmetic consistency, without re-running the native finite transfer.
"""

import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "nexus_qec"
SUMMARY = "c6df820ff360119676e8612cbf26b3039ec538441cb131d14a1d700960ec826b"


def replay(root: Path = FIXTURES) -> tuple[Fraction, ...]:
    """Accept the pinned R5/R6 comparison only, including the two separate axes."""
    raw = (root / "summary.json").read_bytes()
    if sha256(raw).hexdigest() != SUMMARY:
        raise ValueError("unrecognized summary")
    summary = json.loads(raw)
    risks = []
    baseline = {}
    for i, profile in enumerate(summary["profiles"]):
        distance = (41, 41, 51)[i]
        assert profile["distance"] == profile["extraction_rounds"] == distance
        assert profile["physical_wires"] == 10_000_000 * (2 * distance**2 - 1)
        assert sorted(row["basis"] for row in profile["axes"]) == ["x", "z"]
        risk = Fraction(0)
        for row in profile["axes"]:
            path = root / Path(row["receipt"]).name
            data = path.read_bytes()
            if sha256(data).hexdigest() != row["receipt_sha256"]:
                raise ValueError("axis digest mismatch")
            receipt = json.loads(data)
            axis = row["basis"]
            assert receipt["passed"] is True
            assert receipt["distance"] == distance
            assert receipt["physical_qubits"] == 2 * distance**2 - 1
            assert receipt["basis"] == axis
            assert receipt["r1_circuit_sha256"] == row["circuit_sha256"]
            assert receipt["new_graph_sha256"] == row["graph_sha256"]
            finite = Fraction(receipt["finite_upper"])
            tail = Fraction(receipt["tail_upper"])
            assert 0 <= finite <= 1 and 0 <= tail <= 1
            assert finite == Fraction(row["finite_upper"])
            assert tail == Fraction(row["tail_upper"])
            identity = (row["circuit_sha256"], row["graph_sha256"], finite)
            if i == 0:
                baseline[axis] = identity
            elif i == 1:
                assert identity == baseline[axis]
            if i:
                assert tail == min(
                    Fraction(receipt["old_unfocused_tail_upper"]),
                    Fraction(receipt["terminal_focused_tail_upper"]),
                )
            upper = min(Fraction(1), finite + tail)
            assert upper == Fraction(receipt["per_memory_upper"]) == Fraction(row["upper"])
            risk += upper
        risk = min(Fraction(1), risk * 10_000_000)
        assert risk == Fraction(profile["risk_upper"])
        assert (risk <= Fraction(1, 10**23)) == profile["target_1e_minus_23_met"]
        risks.append(risk)
    assert 1 - risks[1] / risks[0] == Fraction(summary["d41_risk_reduction"])
    return tuple(risks)


def test_terminal_profiles():
    baseline, matched, frontier = replay()
    assert Fraction(1, 10**23) < frontier < matched < baseline


@pytest.mark.parametrize("filename", ["summary.json", "matched-x41.json", "optimized-z51.json"])
def test_corrupt_evidence(tmp_path, filename):
    for fixture in FIXTURES.glob("*.json"):
        (tmp_path / fixture.name).write_bytes(fixture.read_bytes())
    with (tmp_path / filename).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        replay(tmp_path)
