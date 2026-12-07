"""What the circuit-like ZX extractor must refuse, checked against the diagram's own meaning.

Added on review (7 December 2026, Claude Fable 5.2). ``ZXDiagram.extract_circuit`` read every
diagram that ``from_circuit`` builds correctly, and still turned a diagram built or edited by
hand into a circuit that was not the diagram's map: a Hadamard edge was dropped wherever the
extractor did not look at the edge's kind, and a fractional phase was rounded to nothing. Of
3,000 randomly changed diagrams, 462 came out as a wrong circuit and 179 ended in a
``KeyError``. The decision-memory entry D-16 promises the opposite: what the tier cannot read,
it refuses.

The check here does not trust the extractor to describe itself. ``_meaning`` works a diagram
out as a tensor network (a Z spider is ``|0..0><0..0| + e^{ia}|1..1><1..1|``, an X spider the
same with a Hadamard on every leg, a Hadamard edge the Hadamard matrix) and shares no code
with the extractor. It is first held to the repository's own ``unitary`` on random circuits,
and only then used as the judge.
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable

import numpy as np
import pytest

from apedp_dyn.vqc.circuit import Circuit, Gate
from apedp_dyn.vqc.equivalence import adjudicate_equivalence, unitary
from apedp_mmlm.quantum_discovery import UnsupportedZXOperation, ZXDiagram

_HADAMARD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_IDENTITY = np.eye(2, dtype=complex)
_ONE_QUBIT = ("h", "x", "z", "s", "sdg", "t", "tdg")


# ---------------------------------------------------------------- the independent judge
def _spider(kind: str, phase_eighths: float, legs: int) -> np.ndarray:
    tensor = np.zeros((2,) * legs, dtype=complex)
    tensor[(0,) * legs] = 1.0
    tensor[(1,) * legs] += np.exp(1j * np.pi * phase_eighths / 4) if legs else 0.0
    if kind == "X":
        for axis in range(legs):
            tensor = np.moveaxis(np.tensordot(_HADAMARD, tensor, axes=([1], [axis])), 0, axis)
    return tensor


def _meaning(diagram: ZXDiagram) -> np.ndarray:
    """The diagram's linear map from inputs to outputs, with qubit 0 as the lowest bit."""
    boundaries = set(diagram.inputs.values()) | set(diagram.outputs.values())
    edges = sorted({(min(u, v), max(u, v)) for u, others in diagram.adj.items() for v in others})
    end: dict[tuple[tuple[int, int], int], int] = {}
    operands: list[object] = []
    for edge in edges:
        u, v = edge
        end[edge, u] = len(end)
        end[edge, v] = len(end)
        matrix = _HADAMARD if diagram.adj[u][v] == "hadamard" else _IDENTITY
        operands += [matrix, [end[edge, u], end[edge, v]]]
    open_leg: dict[int, int] = {}
    for node_id, node in diagram.nodes.items():
        legs = [
            end[(min(node_id, other), max(node_id, other)), node_id]
            for other in sorted(diagram.adj.get(node_id, {}))
        ]
        if node_id in boundaries:
            if len(legs) != 1:
                raise ValueError("a boundary with other than one edge has no single open leg")
            open_leg[node_id] = legs[0]
        else:
            operands += [_spider(node.kind, node.phase_eighths, len(legs)), legs]
    if len(end) > 52:
        raise ValueError("diagram too large for this check")
    qubits = range(diagram.num_qubits - 1, -1, -1)
    out = [open_leg[diagram.outputs[q]] for q in qubits] + [open_leg[diagram.inputs[q]] for q in qubits]
    size = 2 ** diagram.num_qubits
    result: np.ndarray = np.einsum(*operands, out, optimize="greedy").reshape(size, size)
    return result


def _proportional(a: np.ndarray, b: np.ndarray, tolerance: float = 1e-9) -> bool:
    """True when ``a`` is a non-zero multiple of ``b``: a diagram fixes its map up to a scalar."""
    k = int(np.argmax(np.abs(b)))
    if abs(b.flat[k]) < tolerance or abs(a.flat[k]) < tolerance:
        return False
    ratio = a.flat[k] / b.flat[k]
    return bool(np.allclose(a, ratio * b, atol=tolerance * max(1.0, abs(ratio))))


def _random_circuit(rng: random.Random, qubits: int, depth: int) -> Circuit:
    ops = []
    for _ in range(depth):
        if qubits >= 2 and rng.random() < 0.45:
            first, second = rng.sample(range(qubits), 2)
            ops.append(Gate(rng.choice(("cx", "cz")), (first, second)))
        else:
            ops.append(Gate(rng.choice(_ONE_QUBIT), (rng.randrange(qubits),)))
    return Circuit(tuple(ops), num_qubits=qubits)


def _gates(circuit: Circuit) -> list[tuple[str, tuple[int, ...]]]:
    return [(op.name, tuple(op.targets)) for op in circuit.ops if isinstance(op, Gate)]


def test_the_judge_agrees_with_the_referees_unitary_on_circuits() -> None:
    """Before it judges the extractor, the tensor reading is held to ``unitary`` itself."""
    rng = random.Random(7)
    for _ in range(300):
        circuit = _random_circuit(rng, rng.randint(1, 3), rng.randint(0, 6))
        assert _proportional(_meaning(ZXDiagram.from_circuit(circuit)), unitary(circuit)), _gates(circuit)


# ---------------------------------------------------------------- the Hadamard edge
def _wire(diagram: ZXDiagram, qubit: int) -> tuple[int, int]:
    start = diagram.add_spider("boundary", 0, qubit)
    stop = diagram.add_spider("boundary", 0, qubit)
    diagram.inputs[qubit], diagram.outputs[qubit] = start, stop
    return start, stop


def _bare_hadamard_wire() -> ZXDiagram:
    diagram = ZXDiagram(1)
    start, stop = _wire(diagram, 0)
    diagram.add_edge(start, stop, "hadamard")
    return diagram


def _hadamard_into_the_output() -> ZXDiagram:
    diagram = ZXDiagram(1)
    start, stop = _wire(diagram, 0)
    phase = diagram.add_spider("Z", 1, 0)
    diagram.add_edge(start, phase, "plain")
    diagram.add_edge(phase, stop, "hadamard")
    return diagram


def _two_qubit_gate(first_kind: str, second_kind: str, cross: str, hadamard_into: int) -> ZXDiagram:
    diagram = ZXDiagram(2)
    start0, stop0 = _wire(diagram, 0)
    start1, stop1 = _wire(diagram, 1)
    first = diagram.add_spider(first_kind, 0, 0)
    second = diagram.add_spider(second_kind, 0, 1)
    diagram.add_edge(start0, first, "hadamard" if hadamard_into == 0 else "plain")
    diagram.add_edge(start1, second, "hadamard" if hadamard_into == 1 else "plain")
    diagram.add_edge(first, second, cross)
    diagram.add_edge(first, stop0, "plain")
    diagram.add_edge(second, stop1, "plain")
    return diagram


@pytest.mark.parametrize(
    ("build", "what_it_means"),
    [
        (_bare_hadamard_wire, [("h", (0,))]),
        (_hadamard_into_the_output, [("t", (0,)), ("h", (0,))]),
        (lambda: _two_qubit_gate("Z", "X", "plain", 0), [("h", (0,)), ("cx", (0, 1))]),
        (lambda: _two_qubit_gate("Z", "X", "plain", 1), [("h", (1,)), ("cx", (0, 1))]),
        (lambda: _two_qubit_gate("Z", "Z", "hadamard", 0), [("h", (0,)), ("cz", (0, 1))]),
        (lambda: _two_qubit_gate("Z", "Z", "hadamard", 1), [("h", (1,)), ("cz", (0, 1))]),
    ],
    ids=[
        "input to output", "into the output", "into a CX control", "into a CX target",
        "into the first spider of a CZ", "into the second spider of a CZ",
    ],
)
def test_a_hadamard_edge_the_extractor_does_not_read_is_refused(
    build: Callable[[], ZXDiagram], what_it_means: list[tuple[str, tuple[int, ...]]],
) -> None:
    diagram = build()
    meant = Circuit(tuple(Gate(name, targets) for name, targets in what_it_means), diagram.num_qubits)
    # The diagram is a sound one: it means a circuit with an H in it ...
    assert _proportional(_meaning(diagram), unitary(meant))
    # ... which is exactly what the extractor used to leave out. It refuses now.
    with pytest.raises(UnsupportedZXOperation, match="Hadamard edge"):
        diagram.extract_circuit()
    with pytest.raises(UnsupportedZXOperation, match="Hadamard edge"):
        diagram.to_circuit()


def test_a_hadamard_edge_is_still_read_where_it_is_the_h_gate() -> None:
    circuit = Circuit((Gate("h", (0,)), Gate("cx", (0, 1)), Gate("h", (1,)), Gate("t", (1,))), 2)
    extracted = ZXDiagram.from_circuit(circuit).extract_circuit()
    assert _gates(extracted) == _gates(circuit)
    assert adjudicate_equivalence(circuit, extracted).verdict == "VALID"


# ---------------------------------------------------------------- the phase
@pytest.mark.parametrize("phase", [0.5, 1.5, 2.0, 7.25, True, "1", None, 1 + 0j])
def test_a_phase_that_is_not_a_whole_number_of_eighth_turns_is_refused_not_rounded(phase: object) -> None:
    diagram = ZXDiagram(1)
    with pytest.raises(UnsupportedZXOperation, match="whole number of eighth-turns"):
        diagram.add_spider("Z", phase, 0)  # type: ignore[arg-type]
    assert diagram.nodes == {}


@pytest.mark.parametrize("phase", [-1, 8, 9, 17, np.int64(3)])
def test_a_whole_number_of_eighth_turns_is_taken_modulo_a_full_turn(phase: int) -> None:
    diagram = ZXDiagram(1)
    spider = diagram.add_spider("Z", phase, 0)
    assert diagram.nodes[spider].phase_eighths == int(phase) % 8


@pytest.mark.parametrize("qubit", [True, 0.0, "0", None, -1, 2])
def test_a_qubit_that_is_not_a_whole_number_on_the_diagram_is_refused(qubit: object) -> None:
    """``add_spider`` and ``validate`` agree: what one takes, the other does not refuse."""
    diagram = ZXDiagram(2)
    with pytest.raises(UnsupportedZXOperation, match="spider qubit must be a whole number"):
        diagram.add_spider("Z", 0, qubit)  # type: ignore[arg-type]
    assert diagram.nodes == {}


@pytest.mark.parametrize("phase", [0.5, 1.5, 2.0, True])
def test_a_phase_written_onto_a_spider_afterwards_is_refused_by_name(phase: object) -> None:
    """It used to end in a ``KeyError`` from the gate table, or be read as another gate."""
    diagram = ZXDiagram.from_circuit(Circuit((Gate("t", (0,)),), 1))
    spider = next(sid for sid, node in diagram.nodes.items() if node.kind == "Z")
    diagram.nodes[spider].phase_eighths = phase  # type: ignore[assignment]
    with pytest.raises(UnsupportedZXOperation, match="invalid phase or qubit"):
        diagram.validate()
    with pytest.raises(UnsupportedZXOperation, match="invalid phase or qubit"):
        diagram.extract_circuit()


# ---------------------------------------------------------------- the whole class, at random
def _change(rng: random.Random, diagram: ZXDiagram) -> str:
    edges = sorted({(min(u, v), max(u, v)) for u, others in diagram.adj.items() for v in others})
    inner = [sid for sid, node in diagram.nodes.items() if node.kind != "boundary"]
    kind = rng.choice((
        "flip edge", "flip edge", "flip edge", "phase", "spider kind", "drop edge", "add edge",
        "fractional phase",
    ))
    if kind == "flip edge" and edges:
        u, v = rng.choice(edges)
        new = "plain" if diagram.adj[u][v] == "hadamard" else "hadamard"
        diagram.adj[u][v] = diagram.adj[v][u] = new
    elif kind == "phase" and inner:
        diagram.nodes[rng.choice(inner)].phase_eighths = rng.randrange(8)
    elif kind == "fractional phase" and inner:
        diagram.nodes[rng.choice(inner)].phase_eighths = rng.choice((0.5, 1.5, 2.25, 7.5))  # type: ignore[assignment]
    elif kind == "spider kind" and inner:
        node = diagram.nodes[rng.choice(inner)]
        node.kind = "X" if node.kind == "Z" else "Z"
    elif kind == "drop edge" and edges:
        diagram.remove_edge(*rng.choice(edges))
    elif kind == "add edge" and len(inner) >= 2:
        u, v = rng.sample(inner, 2)
        if v not in diagram.adj[u]:
            diagram.adj[u][v] = diagram.adj[v][u] = rng.choice(("plain", "hadamard"))
    return kind


@pytest.mark.parametrize("seed", [20261207, 1, 2])
def test_a_changed_diagram_is_refused_or_extracted_to_exactly_what_it_means(seed: int) -> None:
    """Flip edges, change phases and kinds, add and drop edges: never a wrong circuit, never a crash.

    Seed 20261207 is the one of the first measurement: 462 wrong circuits and 179 ``KeyError``
    in 3,000 before the repair.
    """
    rng = random.Random(seed)
    outcome: Counter[str] = Counter()
    for _ in range(1000):
        circuit = _random_circuit(rng, rng.randint(1, 3), rng.randint(0, 5))
        diagram = ZXDiagram.from_circuit(circuit)
        changes = [_change(rng, diagram) for _ in range(rng.randint(1, 3))]
        try:
            extracted = diagram.extract_circuit()
        except UnsupportedZXOperation:
            outcome["refused"] += 1
            continue
        assert _proportional(_meaning(diagram), unitary(extracted)), (
            f"extracted {_gates(extracted)} from a diagram that means something else; "
            f"it began as {_gates(circuit)} and was changed by {changes}"
        )
        outcome["extracted"] += 1
    # Both happen, so neither "refuse everything" nor "accept everything" would pass.
    assert outcome["refused"] > 300 and outcome["extracted"] > 80, outcome


def test_what_from_circuit_builds_is_read_back_as_the_same_gates() -> None:
    rng = random.Random(20261207)
    for _ in range(300):
        circuit = _random_circuit(rng, rng.randint(1, 5), rng.randint(0, 40))
        extracted = ZXDiagram.from_circuit(circuit).extract_circuit()
        assert sorted(_gates(extracted)) == sorted(_gates(circuit))
        assert adjudicate_equivalence(circuit, extracted).verdict == "VALID"


def test_a_long_wire_is_walked_once() -> None:
    """20,000 gates on one qubit. The walk kept a list and searched it at every step."""
    circuit = Circuit(tuple(Gate("t", (0,)) for _ in range(20_000)), num_qubits=1)
    extracted = ZXDiagram.from_circuit(circuit).extract_circuit()
    assert len(extracted.ops) == 20_000
