"""What the circuit-like ZX extractor reads and what it refuses, checked against the diagram's own meaning.

Added on review (7 December 2026, Claude Fable 5.2). ``ZXDiagram.extract_circuit`` read every
diagram that ``from_circuit`` builds correctly, and still turned a diagram built or edited by
hand into a circuit that was not the diagram's map: a Hadamard edge was dropped wherever the
extractor did not look at the edge's kind, and a fractional phase was rounded to nothing. Of
3,000 randomly changed diagrams, 462 came out as a wrong circuit and 179 ended in a
``KeyError``. The decision-memory entry D-16 promises the opposite: what the tier cannot read,
it refuses.

The first repair refused a Hadamard edge everywhere but in the H encoding. The same day, on the
owner's word, it became one rule that reads it: a Hadamard edge on a wire is an H gate at that
point of the wire. With it came a size limit, a reading of the diagram's state that holds each
field to its type before it compares it, and refusal messages that never print a long value.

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
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest

from apedp_dyn.vqc.circuit import Circuit, CircuitValidationError, Gate
from apedp_dyn.vqc.equivalence import adjudicate_equivalence, unitary
from apedp_mmlm.quantum_discovery import (
    MAX_ZX_SPIDERS,
    UnsupportedZXOperation,
    ZXDiagram,
    ZXSpider,
)

_HADAMARD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_IDENTITY = np.eye(2, dtype=complex)
_ONE_QUBIT = ("h", "x", "z", "s", "sdg", "t", "tdg")
_PHASE_GATES = {0: [], 1: ["t"], 2: ["s"], 3: ["s", "t"], 4: ["z"], 5: ["z", "t"], 6: ["sdg"], 7: ["tdg"]}
#: No refusal may be longer than this, whatever it was handed.
_LONGEST_MESSAGE = 200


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


def _hadamard_into_one_spider(kind: str, phase: int, then: str = "plain") -> ZXDiagram:
    diagram = ZXDiagram(1)
    start, stop = _wire(diagram, 0)
    spider = diagram.add_spider(kind, phase, 0)
    diagram.add_edge(start, spider, "hadamard")
    diagram.add_edge(spider, stop, then)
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


def _hadamard_between_two_cx() -> ZXDiagram:
    diagram = ZXDiagram.from_circuit(Circuit((Gate("cx", (0, 1)), Gate("cx", (0, 1))), 2))
    controls = [sid for sid, node in diagram.nodes.items() if node.kind == "Z" and node.qubit == 0]
    first, second = sorted(controls)
    diagram.adj[first][second] = diagram.adj[second][first] = "hadamard"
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
        (lambda: _hadamard_into_one_spider("X", 4), [("h", (0,)), ("x", (0,))]),
        (lambda: _hadamard_into_one_spider("Z", 0, then="hadamard"), [("h", (0,)), ("h", (0,))]),
        (_hadamard_between_two_cx, [("cx", (0, 1)), ("h", (0,)), ("cx", (0, 1))]),
    ],
    ids=[
        "input to output", "into the output", "into a CX control", "into a CX target",
        "into the first spider of a CZ", "into the second spider of a CZ", "into an X",
        "two in a row", "between two CX on the same pair",
    ],
)
def test_a_hadamard_edge_on_a_wire_is_read_as_an_h_gate_wherever_it_is(
    build: Callable[[], ZXDiagram], what_it_means: list[tuple[str, tuple[int, ...]]],
) -> None:
    """The first six were left out before the review and refused after it; all are read now."""
    diagram = build()
    meant = Circuit(tuple(Gate(name, targets) for name, targets in what_it_means), diagram.num_qubits)
    assert _proportional(_meaning(diagram), unitary(meant))
    extracted = diagram.extract_circuit()
    assert _gates(extracted) == what_it_means
    assert _gates(diagram.to_circuit()) == what_it_means
    assert adjudicate_equivalence(meant, extracted).verdict == "VALID"


@pytest.mark.parametrize("phase", range(8))
def test_a_hadamard_edge_into_a_phase_is_the_h_gate_and_then_the_phase(phase: int) -> None:
    """Phase 0 is how ``from_circuit`` writes H; the other seven used to be refused by name."""
    diagram = _hadamard_into_one_spider("Z", phase)
    expected = [("h", (0,))] + [(name, (0,)) for name in _PHASE_GATES[phase]]
    extracted = diagram.extract_circuit()
    assert _gates(extracted) == expected
    assert _proportional(_meaning(diagram), unitary(extracted))


def test_a_hadamard_edge_is_still_read_where_it_is_the_h_gate() -> None:
    circuit = Circuit((Gate("h", (0,)), Gate("cx", (0, 1)), Gate("h", (1,)), Gate("t", (1,))), 2)
    extracted = ZXDiagram.from_circuit(circuit).extract_circuit()
    assert _gates(extracted) == _gates(circuit)
    assert adjudicate_equivalence(circuit, extracted).verdict == "VALID"


def _wire_edges(diagram: ZXDiagram) -> list[tuple[int, int]]:
    return sorted({
        (min(u, v), max(u, v))
        for u, others in diagram.adj.items() for v in others
        if diagram.nodes[u].qubit == diagram.nodes[v].qubit
    })


@pytest.mark.parametrize("seed", [20261207, 3])
def test_any_set_of_wire_edges_made_hadamard_is_read_and_read_right(seed: int) -> None:
    """Not one refusal: flipping a wire edge keeps a diagram circuit-like, so it has a reading."""
    rng = random.Random(seed)
    edges_made = gates_read = 0
    for _ in range(400):
        diagram = ZXDiagram.from_circuit(_random_circuit(rng, rng.randint(1, 3), rng.randint(0, 6)))
        share = rng.choice((0.1, 0.5, 1.0))
        for u, v in _wire_edges(diagram):
            if rng.random() < share:
                new = "plain" if diagram.adj[u][v] == "hadamard" else "hadamard"
                diagram.adj[u][v] = diagram.adj[v][u] = new
        extracted = diagram.extract_circuit()
        assert _proportional(_meaning(diagram), unitary(extracted)), _gates(extracted)
        edges_made += sum(diagram.adj[u][v] == "hadamard" for u, v in _wire_edges(diagram))
        gates_read += sum(name == "h" for name, _targets in _gates(extracted))
    assert edges_made == gates_read > 1000


def _wire_path(diagram: ZXDiagram, qubit: int) -> list[int]:
    path = [diagram.inputs[qubit]]
    while path[-1] != diagram.outputs[qubit]:
        previous = path[-2] if len(path) > 1 else None
        path.append(next(
            other for other in diagram.adj[path[-1]]
            if diagram.nodes[other].qubit == qubit and other != previous
        ))
    return path


def test_wire_edges_made_hadamard_on_diagrams_larger_than_the_judge_can_hold() -> None:
    """Up to 5 qubits and 40 gates, where the order of the gates read off many wires matters.

    The meaning is worked out from the circuit, not from the diagram: on each wire, edge ``i`` comes
    just before the ``i``-th gate on that wire (the last edge after the last gate), and
    ``from_circuit`` makes it a Hadamard edge exactly when that gate is an H. After the flips an H
    belongs wherever an edge is a Hadamard edge, and an H gate itself adds nothing more.
    """
    rng = random.Random(20261207)
    for _ in range(150):
        qubits = rng.randint(2, 5)
        circuit = _random_circuit(rng, qubits, rng.randint(5, 40))
        diagram = ZXDiagram.from_circuit(circuit)
        paths = {qubit: _wire_path(diagram, qubit) for qubit in range(qubits)}
        share = rng.choice((0.05, 0.3, 1.0))
        for path in paths.values():
            for u, v in pairwise(path):
                if rng.random() < share:
                    new = "plain" if diagram.adj[u][v] == "hadamard" else "hadamard"
                    diagram.adj[u][v] = diagram.adj[v][u] = new
        hadamard = {
            qubit: [diagram.adj[u][v] == "hadamard" for u, v in pairwise(path)]
            for qubit, path in paths.items()
        }
        met = dict.fromkeys(range(qubits), 0)
        meant: list[Gate] = []
        for gate in circuit.ops:
            assert isinstance(gate, Gate)
            for qubit in gate.targets:
                if hadamard[qubit][met[qubit]]:
                    meant.append(Gate("h", (qubit,)))
                met[qubit] += 1
            if gate.name != "h":
                meant.append(gate)
        meant += [Gate("h", (qubit,)) for qubit in range(qubits) if hadamard[qubit][met[qubit]]]
        extracted = diagram.extract_circuit()
        assert _proportional(unitary(extracted), unitary(Circuit(tuple(meant), qubits))), _gates(circuit)


# ---------------------------------------------------------------- the phase
@pytest.mark.parametrize("phase", [0.5, 1.5, 2.0, 7.25, True, "1", None, 1 + 0j])
def test_a_phase_that_is_not_a_whole_number_of_eighth_turns_is_refused_not_rounded(phase: object) -> None:
    diagram = ZXDiagram(1)
    with pytest.raises(UnsupportedZXOperation, match="whole number of eighth-turns"):
        diagram.add_spider("Z", phase, 0)  # type: ignore[arg-type]
    assert diagram.nodes == {}


@pytest.mark.parametrize(
    "phase", [-1, 8, 9, 17, np.int64(3), 10**5000 + 3],
    ids=["-1", "8", "9", "17", "numpy's 3", "5,001 digits"],
)
def test_a_whole_number_of_eighth_turns_is_taken_modulo_a_full_turn(phase: int) -> None:
    diagram = ZXDiagram(1)
    spider = diagram.add_spider("Z", phase, 0)
    assert diagram.nodes[spider].phase_eighths == int(phase) % 8


@pytest.mark.parametrize(
    "qubit", [True, 0.0, "0", None, -1, 2, 10**5000],
    ids=["True", "0.0", "a text", "None", "-1", "2", "5,001 digits"],
)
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


# ---------------------------------------------------------------- the size limit
def test_the_limit_is_the_number_decision_memory_d16_names() -> None:
    """Changing it is a decision: D-16 says how, and this line changes with it."""
    assert MAX_ZX_SPIDERS == 30_000


@pytest.mark.parametrize(
    "qubits", [MAX_ZX_SPIDERS // 2 + 1, 10**9, 10**5000, 10**100_000],
    ids=["one too many", "a billion", "5,001 digits", "100,001 digits"],
)
def test_more_qubits_than_a_diagram_can_hold_are_refused_when_it_is_made(qubits: int) -> None:
    """``ZXDiagram(10**9).validate()`` used to build a set of a billion numbers."""
    with pytest.raises(UnsupportedZXOperation, match="spiders a diagram may hold") as refusal:
        ZXDiagram(qubits)
    assert len(str(refusal.value)) <= _LONGEST_MESSAGE
    with pytest.raises(UnsupportedZXOperation, match="spiders a diagram may hold"):
        ZXDiagram.from_circuit(Circuit((), qubits))


@pytest.mark.parametrize(
    ("gate", "how_many", "qubits"),
    [
        (Gate("t", (0,)), MAX_ZX_SPIDERS - 1, 1),
        (Gate("cx", (0, 1)), MAX_ZX_SPIDERS // 2, 2),
        (Gate("h", (0,)), 10_000_000, 1),
    ],
    ids=["one gate too many", "gates under the limit, spiders over it", "ten million gates"],
)
def test_a_circuit_that_needs_more_spiders_than_the_limit_is_refused(
    gate: Gate, how_many: int, qubits: int,
) -> None:
    """Ten million gates held the caller for more than eight seconds; 200,000 for three."""
    with pytest.raises(UnsupportedZXOperation, match="a diagram may hold") as refusal:
        ZXDiagram.from_circuit(Circuit((gate,) * how_many, qubits))
    assert len(str(refusal.value)) <= _LONGEST_MESSAGE


class _Tripwire:
    """An operation that must not be looked at: any reading of it fails the test."""

    def __getattribute__(self, name: str) -> object:
        raise AssertionError(f"an operation was read ({name}) before the circuit's size was checked")


def test_a_circuit_over_the_limit_is_refused_without_one_operation_being_read() -> None:
    circuit = Circuit((_Tripwire(),) * (MAX_ZX_SPIDERS + 1), 1)  # type: ignore[arg-type]
    with pytest.raises(UnsupportedZXOperation, match="a diagram may hold"):
        ZXDiagram.from_circuit(circuit)


def test_the_largest_diagram_is_built_and_read_back_in_one_walk() -> None:
    """A wire of the limit's length. The walk once kept a list and searched it at every step."""
    circuit = Circuit((Gate("t", (0,)),) * (MAX_ZX_SPIDERS - 2), num_qubits=1)
    diagram = ZXDiagram.from_circuit(circuit)
    assert len(diagram.nodes) == MAX_ZX_SPIDERS
    assert len(diagram.extract_circuit().ops) == MAX_ZX_SPIDERS - 2
    with pytest.raises(UnsupportedZXOperation, match="at most"):
        diagram.add_spider("Z", 0, 0)
    assert len(diagram.nodes) == MAX_ZX_SPIDERS


def test_a_diagram_written_past_the_limit_is_refused_before_it_is_walked() -> None:
    diagram = ZXDiagram.from_circuit(Circuit((Gate("t", (0,)),), 1))
    for sid in range(100, 100 + MAX_ZX_SPIDERS):
        diagram.nodes[sid] = ZXSpider(sid, "Z", 0, 0)
    with pytest.raises(UnsupportedZXOperation, match="more than the 30,000 a diagram may hold") as refusal:
        diagram.extract_circuit()
    assert len(str(refusal.value)) <= _LONGEST_MESSAGE


def test_more_than_three_edges_at_a_spider_are_refused_before_they_are_walked() -> None:
    """Every spider joined to every other: 44,850 edges at 302 spiders."""
    diagram = ZXDiagram(1)
    start, stop = _wire(diagram, 0)
    inner = [diagram.add_spider("Z", 0, 0) for _ in range(300)]
    for index, u in enumerate(inner):
        for v in inner[index + 1:]:
            diagram.adj[u][v] = diagram.adj[v][u] = "plain"
    diagram.add_edge(start, inner[0])
    diagram.add_edge(inner[-1], stop)
    with pytest.raises(UnsupportedZXOperation, match="more than three at a spider"):
        diagram.validate()


# ---------------------------------------------------------------- the state, and what a refusal says
class _NeverPrinted:
    """A value whose own description must not be asked for."""

    def __repr__(self) -> str:
        raise AssertionError("a refusal asked a value to print itself")

    __str__ = __repr__


def _small() -> ZXDiagram:
    """T on qubit 0, then CX: inputs 0 and 1, the T spider 2, the CX spiders 3 and 4, outputs 5 and 6."""
    return ZXDiagram.from_circuit(Circuit((Gate("t", (0,)), Gate("cx", (0, 1))), 2))


def _set(target: object, name: str, value: object) -> None:
    setattr(target, name, value)


_HAND_WRITTEN_STATES: dict[str, Callable[[ZXDiagram], None]] = {
    "num_qubits a billion": lambda d: _set(d, "num_qubits", 10**9),
    "num_qubits a fraction": lambda d: _set(d, "num_qubits", 2.5),
    "num_qubits a text": lambda d: _set(d, "num_qubits", "2"),
    "num_qubits True": lambda d: _set(d, "num_qubits", True),
    "num_qubits None": lambda d: _set(d, "num_qubits", None),
    "nodes a list": lambda d: _set(d, "nodes", list(d.nodes.values())),
    "adj None": lambda d: _set(d, "adj", None),
    "inputs a list": lambda d: _set(d, "inputs", [0, 1]),
    "outputs None": lambda d: _set(d, "outputs", None),
    "an input named by a list": lambda d: d.inputs.__setitem__(0, [0]),  # type: ignore[call-overload]
    "an output named by a text": lambda d: d.outputs.__setitem__(1, "6"),  # type: ignore[call-overload]
    "a text id": lambda d: d.nodes.__setitem__("a", ZXSpider("a", "Z", 0, 0)),  # type: ignore[index, arg-type]
    "an id of 5,000 digits": lambda d: d.nodes.__setitem__(10**5000, ZXSpider(10**5000, "Z", 0, 0)),
    "a record that is None": lambda d: d.nodes.__setitem__(50, None),  # type: ignore[call-overload]
    "a record that is a dict": lambda d: d.nodes.__setitem__(50, {"spider_id": 50}),  # type: ignore[call-overload]
    "a record under another id": lambda d: d.nodes.__setitem__(50, ZXSpider(51, "Z", 0, 0)),
    "a kind that is a list": lambda d: _set(d.nodes[2], "kind", ["Z"]),
    "a kind that is an array": lambda d: _set(d.nodes[2], "kind", np.array(["Z", "X"])),
    "a kind that is another text": lambda d: _set(d.nodes[2], "kind", "Y"),
    "a qubit that is an array": lambda d: _set(d.nodes[2], "qubit", np.array([0, 1])),
    "a qubit of 5,000 digits": lambda d: _set(d.nodes[2], "qubit", 10**5000),
    "a phase that is an array": lambda d: _set(d.nodes[2], "phase_eighths", np.array([1, 2])),
    "a phase that is never printed": lambda d: _set(d.nodes[2], "phase_eighths", _NeverPrinted()),
    "edges of a spider None": lambda d: d.adj.__setitem__(2, None),  # type: ignore[call-overload]
    "edges of a spider a list": lambda d: d.adj.__setitem__(2, list(d.adj[2])),  # type: ignore[call-overload]
    "an edge kind that is a list": lambda d: d.adj[0].__setitem__(2, ["plain"]),  # type: ignore[call-overload]
    "an edge kind that is an array": lambda d: d.adj[0].__setitem__(2, np.array(["plain"])),  # type: ignore[call-overload]
    "an edge kind never printed": lambda d: d.adj[0].__setitem__(2, _NeverPrinted()),  # type: ignore[call-overload]
    "an edge one way only": lambda d: d.adj[0].pop(2),
    "an edge to a spider that is not there": lambda d: d.adj[2].__setitem__(99, "plain"),
    "an edge from a spider to itself": lambda d: d.adj[2].__setitem__(2, "plain"),
    "edges recorded for a spider that is not there": lambda d: d.adj.__setitem__(99, {2: "plain"}),
}


@pytest.mark.parametrize("name", sorted(_HAND_WRITTEN_STATES))
def test_a_state_written_by_hand_is_refused_by_name_and_briefly(name: str) -> None:
    """Each of these ended in a ``TypeError``, an ``AttributeError`` or a ``ValueError`` before."""
    diagram = _small()
    _HAND_WRITTEN_STATES[name](diagram)
    for read in (diagram.validate, diagram.extract_circuit, diagram.to_circuit):
        with pytest.raises(UnsupportedZXOperation) as refusal:
            read()
        assert len(str(refusal.value)) <= _LONGEST_MESSAGE


_LONG_OR_UNPRINTABLE: list[object] = [
    10**5000, "Z" * 10_000_000, _NeverPrinted(), ["Z"], np.array(["Z"]), None, 2.5, b"Z", {"Z": 1},
]


@pytest.mark.parametrize("value", _LONG_OR_UNPRINTABLE, ids=lambda value: type(value).__name__)
def test_what_a_writing_method_is_handed_is_refused_briefly_and_never_asked_to_print_itself(
    value: object,
) -> None:
    """A 5,000-digit id ended in ``ValueError``; a long name made a message as long as itself."""
    diagram = _small()
    attempts: list[Callable[[], object]] = [
        lambda: diagram.add_spider(value, 0, 0),  # type: ignore[arg-type]
        lambda: diagram.add_spider("Z", 0, value),  # type: ignore[arg-type]
        lambda: diagram.add_edge(value, 2),  # type: ignore[arg-type]
        lambda: diagram.add_edge(2, value),  # type: ignore[arg-type]
        lambda: diagram.add_edge(0, 3, value),  # type: ignore[arg-type]
        lambda: diagram.remove_edge(value, 2),  # type: ignore[arg-type]
        lambda: ZXDiagram(value),  # type: ignore[arg-type]
        lambda: ZXDiagram.from_circuit(value),  # type: ignore[arg-type]
        lambda: ZXDiagram.from_circuit(Circuit((Gate(value, (0,)),), 1)),  # type: ignore[arg-type]
        lambda: ZXDiagram.from_circuit(Circuit((Gate("t", value),), 1)),  # type: ignore[arg-type]
        lambda: ZXDiagram.from_circuit(Circuit((Gate("t", (value,)),), 1)),  # type: ignore[arg-type]
        lambda: ZXDiagram.from_circuit(Circuit((), value)),  # type: ignore[arg-type]
    ]
    before = (dict(diagram.nodes), {sid: dict(edges) for sid, edges in diagram.adj.items()})
    for attempt in attempts:
        with pytest.raises(UnsupportedZXOperation) as refusal:
            attempt()
        assert len(str(refusal.value)) <= _LONGEST_MESSAGE
    assert (dict(diagram.nodes), {sid: dict(edges) for sid, edges in diagram.adj.items()}) == before


class _TextWithTraps(str):
    """A text of another type: its characters are taken, and none of its own methods is asked."""

    def _trap(self, *_arguments: object) -> None:
        raise AssertionError("a method of the value itself was called")

    __eq__ = __hash__ = __str__ = __repr__ = lower = _trap  # type: ignore[assignment]


def test_a_text_of_another_type_is_taken_as_its_plain_characters() -> None:
    """``numpy.str_`` is what NumPy's random choice returns; a kind or a name of that type is a text."""
    diagram = ZXDiagram(1)
    start = diagram.add_spider(np.str_("boundary"), 0, 0)
    stop = diagram.add_spider(_TextWithTraps("boundary"), 0, 0)
    diagram.inputs[0], diagram.outputs[0] = start, stop
    spider = diagram.add_spider(_TextWithTraps("Z"), 1, 0)
    diagram.add_edge(start, spider, np.str_("hadamard"))
    diagram.add_edge(spider, stop, _TextWithTraps("plain"))
    assert all(type(node.kind) is str for node in diagram.nodes.values())
    assert all(type(kind) is str for edges in diagram.adj.values() for kind in edges.values())
    assert _gates(diagram.extract_circuit()) == [("h", (0,)), ("t", (0,))]
    for not_a_kind in (_TextWithTraps("Y"), np.str_("")):
        with pytest.raises(UnsupportedZXOperation, match="unsupported spider kind"):
            diagram.add_spider(not_a_kind, 0, 0)
    circuit = Circuit((Gate(np.str_("h"), (np.int64(0),)), Gate(np.str_("cx"), [np.int64(0), 1])), 2)
    extracted = ZXDiagram.from_circuit(circuit).extract_circuit()
    assert _gates(extracted) == [("h", (0,)), ("cx", (0, 1))]
    assert all(type(q) is int for _name, targets in _gates(extracted) for q in targets)


def test_add_spider_does_not_replace_a_record_written_by_hand() -> None:
    diagram = ZXDiagram(1)
    diagram.nodes[0] = ZXSpider(0, "Z", 3, 0)
    with pytest.raises(UnsupportedZXOperation, match="already in use"):
        diagram.add_spider("X", 4, 0)
    assert diagram.nodes[0].kind == "Z"


def test_remove_edge_takes_only_spiders_of_the_diagram_and_no_edge_is_not_an_error() -> None:
    diagram = _small()
    diagram.remove_edge(0, 5)  # two boundaries with no edge between them
    with pytest.raises(UnsupportedZXOperation, match="unknown spider"):
        diagram.remove_edge(0, 99)
    assert 99 not in diagram.adj
    diagram.validate()


# ---------------------------------------------------------------- what from_circuit is handed
@pytest.mark.parametrize("make", [iter, lambda gates: (gate for gate in gates)], ids=["iterator", "generator"])
def test_operations_that_can_be_read_only_once_are_refused(make: Callable[[tuple[Gate, ...]], object]) -> None:
    """They passed the check, were empty when the diagram was built, and came out as the identity."""
    circuit = Circuit(make((Gate("x", (0,)), Gate("t", (0,)))), 1)  # type: ignore[arg-type]
    with pytest.raises(UnsupportedZXOperation, match="a tuple or a list"):
        ZXDiagram.from_circuit(circuit)


def test_operations_in_a_list_are_read_as_from_a_tuple() -> None:
    gates = [Gate("x", (0,)), Gate("t", (0,))]
    extracted = ZXDiagram.from_circuit(Circuit(gates, 1)).extract_circuit()  # type: ignore[arg-type]
    assert _gates(extracted) == [("x", (0,)), ("t", (0,))]


@pytest.mark.parametrize(
    "gate",
    [
        Gate("t", (0,), params=np.array([0.0, 1.0])),  # type: ignore[arg-type]
        Gate("t", (0,), condition=None),  # type: ignore[arg-type]
        Gate("t", (0,), condition="c0"),  # type: ignore[arg-type]
        Gate("t", (True,)),
        Gate("t", (0.0,)),  # type: ignore[arg-type]
        Gate("t", ("0",)),  # type: ignore[arg-type]
        Gate("t", "0"),  # type: ignore[arg-type]
        Gate("cx", (0, 0)),
        Gate("cx", (0, 10**5000)),
    ],
    ids=[
        "parameters an array", "condition None", "condition a text", "target True", "target a fraction",
        "target a text", "targets a text", "the same qubit twice", "a target of 5,000 digits",
    ],
)
def test_a_gate_whose_fields_are_not_what_a_gate_holds_is_refused(gate: Gate) -> None:
    with pytest.raises(UnsupportedZXOperation) as refusal:
        ZXDiagram.from_circuit(Circuit((gate,), 2))
    assert len(str(refusal.value)) <= _LONGEST_MESSAGE


def test_a_field_this_tier_does_not_read_is_left_to_the_circuits_own_validation() -> None:
    """Bits and ancillas are not read here. What their validation raises is a refusal either way."""
    with pytest.raises(UnsupportedZXOperation, match="own validation could not read it"):
        ZXDiagram.from_circuit(Circuit((Gate("t", (0,)),), 1, num_bits=None))  # type: ignore[arg-type]
    with pytest.raises(CircuitValidationError, match="num_bits must be non-negative"):
        ZXDiagram.from_circuit(Circuit((Gate("t", (0,)),), 1, num_bits=-1))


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
    assert outcome["refused"] > 300 and outcome["extracted"] > 300, outcome


#: Values of the kinds a careless or hostile writer puts where a spider's field, an id or an
#: edge belongs. None of them may end a reading in anything but a refusal or the right circuit.
_TROUBLE: tuple[object, ...] = (
    None, True, False, 0, 1, 2, -1, 7, 8, 2.5, float("nan"), float("inf"), 10**20, 10**5000, "Z", "X",
    "boundary", "plain", "hadamard", "", b"Z", ("Z",), ["Z"], {}, {1}, frozenset({1}), np.int64(1),
    np.int64(4), np.float64(1.0), np.bool_(True), np.array([1, 2]), Fraction(1, 2), Fraction(3),
    Decimal(1), 1 + 2j, _NeverPrinted(),
)
#: Values of the right type, which may leave the diagram a sound one (and then it must be read right).
_PLAUSIBLE: tuple[object, ...] = (0, 1, 2, 4, 7, np.int64(1), np.int64(4), "Z", "X", "plain", "hadamard")


def _hashable(value: object) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _corrupt(rng: random.Random, diagram: ZXDiagram, qubits: int) -> str:
    """Write one troublesome value somewhere into the diagram's state; returns where.

    ``qubits`` is the diagram's true number of qubits: what is drawn here must not depend on a
    value an earlier call has already spoiled.
    """
    value = rng.choice(_PLAUSIBLE if rng.random() < 0.3 else _TROUBLE)
    key = rng.choice([candidate for candidate in _TROUBLE if _hashable(candidate)])
    ids = list(diagram.nodes)
    sid = rng.choice(ids)
    where = rng.choice((
        "kind", "phase", "qubit", "spider id", "a record", "a new record", "edges of a spider",
        "an edge kind", "a new edge", "an input", "an output", "a new input", "num_qubits",
        "a whole container",
    ))
    if where == "kind":
        diagram.nodes[sid].kind = value  # type: ignore[assignment]
    elif where == "phase":
        diagram.nodes[sid].phase_eighths = value  # type: ignore[assignment]
    elif where == "qubit":
        diagram.nodes[sid].qubit = value  # type: ignore[assignment]
    elif where == "spider id":
        diagram.nodes[sid].spider_id = value  # type: ignore[assignment]
    elif where == "a record":
        diagram.nodes[sid] = value  # type: ignore[assignment]
    elif where == "a new record":
        diagram.nodes[key] = ZXSpider(key, "Z", 0, 0)  # type: ignore[index, arg-type]
    elif where == "edges of a spider":
        diagram.adj[sid] = value  # type: ignore[assignment]
    elif where == "an edge kind" and diagram.adj.get(sid):
        other = rng.choice(list(diagram.adj[sid]))
        diagram.adj[sid][other] = value  # type: ignore[assignment]
        if rng.random() < 0.5:
            diagram.adj[other][sid] = value  # type: ignore[assignment]
    elif where == "a new edge":
        diagram.adj[sid][key] = "plain"  # type: ignore[index]
    elif where == "an input":
        diagram.inputs[rng.randrange(qubits)] = value  # type: ignore[assignment]
    elif where == "an output":
        diagram.outputs[rng.randrange(qubits)] = value  # type: ignore[assignment]
    elif where == "a new input":
        diagram.inputs[key] = sid  # type: ignore[index]
    elif where == "num_qubits":
        diagram.num_qubits = value  # type: ignore[assignment]
    elif where == "a whole container":
        setattr(diagram, rng.choice(("nodes", "adj", "inputs", "outputs")), value)
    return where


@pytest.mark.parametrize("seed", [20261207, 11])
def test_a_troublesome_value_anywhere_in_the_state_ends_in_a_refusal_or_the_right_circuit(seed: int) -> None:
    """The state's types, at random: any other exception fails this test by leaving it."""
    rng = random.Random(seed)
    outcome: Counter[str] = Counter()
    for _ in range(1500):
        qubits = rng.randint(1, 3)
        diagram = ZXDiagram.from_circuit(_random_circuit(rng, qubits, rng.randint(0, 5)))
        places = []
        for _ in range(rng.randint(1, 2)):
            try:
                places.append(_corrupt(rng, diagram, qubits))
            except (TypeError, AttributeError, KeyError):
                places.append("nowhere: the state was already too broken to write into")
        try:
            extracted = diagram.extract_circuit()
        except UnsupportedZXOperation as refusal:
            assert len(str(refusal)) <= _LONGEST_MESSAGE, places
            outcome["refused"] += 1
            continue
        # Some values do no harm (a qubit written as numpy's 1, a kind written as "Z" again).
        assert _proportional(_meaning(diagram), unitary(extracted)), places
        outcome["extracted"] += 1
    # Both happen: most values are refused, and the few that leave a sound diagram are read right.
    assert outcome["refused"] > 1300 and outcome["extracted"] >= 10, outcome


def test_what_from_circuit_builds_is_read_back_as_the_same_gates() -> None:
    rng = random.Random(20261207)
    for _ in range(300):
        circuit = _random_circuit(rng, rng.randint(1, 5), rng.randint(0, 40))
        extracted = ZXDiagram.from_circuit(circuit).extract_circuit()
        assert sorted(_gates(extracted)) == sorted(_gates(circuit))
        assert adjudicate_equivalence(circuit, extracted).verdict == "VALID"
