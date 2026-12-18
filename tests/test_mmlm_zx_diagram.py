"""Regression tests for the circuit-like MMLM ZX translation and extraction tier."""

import pytest

from apedp_dyn.vqc.circuit import Circuit, Gate, Measure
from apedp_dyn.vqc.equivalence import adjudicate_equivalence
from apedp_mmlm.quantum_discovery import (
    UnsupportedZXOperation,
    ZXDiagram,
    optimize_clifford_plus_t_zx,
)


def test_round_trip_extracts_real_circuit_and_preserves_unitary():
    original = Circuit(
        (
            Gate("h", (0,)),
            Gate("t", (1,)),
            Gate("cx", (0, 1)),
            Gate("sdg", (1,)),
            Gate("cz", (1, 2)),
            Gate("x", (2,)),
            Gate("z", (0,)),
            Gate("tdg", (0,)),
            Gate("s", (2,)),
        ),
        num_qubits=3,
    )
    diagram = ZXDiagram.from_circuit(original)

    assert set(diagram.inputs) == {0, 1, 2}
    assert set(diagram.outputs) == {0, 1, 2}
    extracted = diagram.extract_circuit()
    assert extracted.ops
    assert adjudicate_equivalence(original, extracted).verdict == "VALID"
    assert adjudicate_equivalence(original, diagram.to_circuit()).verdict == "VALID"


def test_identity_circuit_has_explicit_input_output_wire_boundaries():
    original = Circuit((), num_qubits=3)
    diagram = ZXDiagram.from_circuit(original)

    assert len(diagram.nodes) == 6
    assert diagram.extract_circuit().ops == ()
    assert diagram.to_circuit().ops == ()
    assert adjudicate_equivalence(original, diagram.to_circuit()).verdict == "VALID"


@pytest.mark.parametrize(
    "operation",
    [
        Gate("y", (0,)),
        Gate("swap", (0, 1)),
        Gate("rx", (0,), params=(0.25,)),
        Gate("ccx", (0, 1, 2)),
        Gate("t", (0,), condition=((0, True),)),
        Measure(0, 0),
    ],
)
def test_unsupported_or_nonunitary_operations_are_refused(operation):
    num_bits = 1
    circuit = Circuit((operation,), num_qubits=3, num_bits=num_bits)
    with pytest.raises(UnsupportedZXOperation):
        ZXDiagram.from_circuit(circuit)


def test_to_circuit_does_not_turn_an_uninitialised_graph_into_identity():
    diagram = ZXDiagram(1)
    diagram.add_spider("boundary", 0, 0)
    with pytest.raises(UnsupportedZXOperation):
        diagram.to_circuit()


def test_broken_wire_is_refused():
    diagram = ZXDiagram.from_circuit(Circuit((Gate("t", (0,)),), num_qubits=1))
    phase_spider = next(sid for sid, spider in diagram.nodes.items() if spider.kind == "Z")
    diagram.remove_edge(diagram.inputs[0], phase_spider)
    with pytest.raises(UnsupportedZXOperation):
        diagram.extract_circuit()


def test_legacy_local_optimizer_refuses_conditional_phase_fusion():
    circuit = Circuit(
        (
            Gate("t", (0,), condition=((0, True),)),
            Gate("t", (0,), condition=((0, False),)),
        ),
        num_qubits=1,
        num_bits=1,
    )
    with pytest.raises(UnsupportedZXOperation):
        optimize_clifford_plus_t_zx(circuit)


def test_cnot_uses_plain_z_to_x_cross_edge_and_cz_uses_hadamard_z_to_z():
    original = Circuit((Gate("cx", (0, 1)), Gate("cz", (1, 2))), num_qubits=3)
    diagram = ZXDiagram.from_circuit(original)
    cross = []
    for left, neighbours in diagram.adj.items():
        for right, kind in neighbours.items():
            if left < right and diagram.nodes[left].qubit != diagram.nodes[right].qubit:
                cross.append((diagram.nodes[left].kind, diagram.nodes[right].kind, kind))
    assert ("Z", "X", "plain") in cross
    assert ("Z", "Z", "hadamard") in cross
    assert adjudicate_equivalence(original, diagram.extract_circuit()).verdict == "VALID"
