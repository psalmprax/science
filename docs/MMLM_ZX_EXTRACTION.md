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
