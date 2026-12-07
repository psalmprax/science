# Circuit-like ZX extraction in MMLM

Status: experimental.

The MMLM ZX adapter now builds an explicit input-to-output graph for the
unconditional unitary subset H, X, Z, S, Sdg, T, Tdg, CX and CZ. The graph
stores one ordered wire per qubit. CNOT is represented by a Z-control spider
and an X-target spider joined by a plain edge; CZ is represented by two
Z-spiders joined by a Hadamard edge.

ZXDiagram.extract_circuit() traverses every input/output wire, identifies
paired cross-wire spiders, builds per-wire event dependencies, and topologically
emits gates. to_circuit() calls this extractor before the small legacy local
gate-sequence optimizer. It never substitutes an empty circuit when extraction
fails.

This is deliberately NOT a general ZX synthesis engine. It does not yet
implement graph-like normalisation, spider fusion on arbitrary graphs,
local complementation, pivoting, phase teleportation, scalar calculus,
arbitrary-angle phases, measurement calculus, ancilla-based extraction or
completeness/optimality claims. It refuses conditional gates, measurements,
reset, noise, parameterised rotations, unsupported gate types, malformed
boundaries, non-circuit-like degrees, ambiguous cross edges and cyclic wire
orderings.

The old function name optimize_clifford_plus_t_zx remains as a compatibility
entry point for a local gate-sequence rewrite baseline. It is not a graph
rewriter. Conditional gates are refused rather than having their predicates
dropped during phase fusion.

Correctness is tested with the independent VQC adjudicate_equivalence
referee. This feature remains experimental and is not enabled in a default
compilation or promotion route.

## Found on review, not yet repaired (7 December 2026)

Checked by Claude Fable 5.2 against the scope above.

- **From a circuit, it holds.** 2,000 random circuits of the supported gates (1 to 5 qubits, up to 40 gates) were
  turned into a diagram and back. Each came back as the same gates and `VALID` by `adjudicate_equivalence`.
- **A Hadamard edge is dropped without a refusal in four places** of a diagram built or edited by hand: straight
  from an input to an output (extracted as the identity), into an output, into the control or target spider of a
  CX, and into a spider of a CZ. The extractor reads a wire edge's kind only on the way into a phase spider.
- **A fractional phase is rounded down.** `add_spider("Z", 0.5, q)` stores no phase, so half an eighth-turn is
  extracted as nothing.
- `to_circuit()` returns what `extract_circuit()` returns. It does not run the local optimiser afterwards, which
  the text above still says.
- Building and extracting take time that grows with the square of a wire's length: 32,000 gates on one qubit took
  about 3 s each way.

`from_circuit` builds none of the diagrams in the second and third points, and nothing in the repository calls
the extractor on a diagram from elsewhere. Until they are refused, treat a circuit extracted from a hand-built
diagram as unchecked and put it through the referee.
