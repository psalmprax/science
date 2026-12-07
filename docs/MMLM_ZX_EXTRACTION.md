# Circuit-like ZX extraction in MMLM

Status: experimental.

The MMLM ZX adapter now builds an explicit input-to-output graph for the
unconditional unitary subset H, X, Z, S, Sdg, T, Tdg, CX and CZ. The graph
stores one ordered wire per qubit. CNOT is represented by a Z-control spider
and an X-target spider joined by a plain edge; CZ is represented by two
Z-spiders joined by a Hadamard edge.

ZXDiagram.extract_circuit() traverses every input/output wire, identifies
paired cross-wire spiders, builds per-wire event dependencies, and topologically
emits gates. to_circuit() returns what this extractor returns and runs no
optimizer afterwards. It never substitutes an empty circuit when extraction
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

## Found on review and repaired (7 December 2026)

Checked and repaired by Claude Fable 5.2, on the owner's word ("close these gaps").

**The check.** A diagram is worked out as a tensor network: a Z spider is `|0..0><0..0| + e^{ia}|1..1><1..1|`,
an X spider the same with a Hadamard on every leg, a Hadamard edge the Hadamard matrix. That shares no code with
the extractor. It was first held to the referee's own `unitary` on random circuits, then used as the judge of
3,000 diagrams changed at random (an edge's kind flipped, a phase or a spider's kind changed, an edge added or
dropped).

| | refused | extracted, and right | extracted, and wrong | ended in `KeyError` |
| :--- | ---: | ---: | ---: | ---: |
| before | 1,877 | 482 | **462** | **179** |
| after | 2,519 | 481 | 0 | 0 |

Over eight seeds, 24,000 diagrams after the repair: none extracted to a wrong circuit, none ending in an error
that is not a refusal. One diagram of this seed that was right before is refused now: its two dropped edges had
happened to cancel.

**What was wrong, and the rule that closes it.**

- *A Hadamard edge was dropped wherever the extractor did not look at an edge's kind:* straight from an input to
  an output (extracted as the identity), into an output, into the control or target spider of a CX, into a spider
  of a CZ. **Now one rule covers every wire edge, the last one into the output included: a Hadamard edge is read
  only on the way into a zero-phase Z spider with no cross-wire edge, which is how `from_circuit` writes an H
  gate. Anywhere else the diagram is refused.**
- *A fractional phase was rounded down:* `add_spider("Z", 0.5, q)` stored no phase. **Now a phase is a whole
  number of eighth-turns or the spider is refused,** at `add_spider` and, for a phase written onto a spider
  afterwards, at `validate`. A spider's qubit is held to the same: a whole number, not `True` and not `0.0`.
- *The wire walk took time that grew with the square of a wire's length.* It is linear now: 32,000 gates on one
  qubit take 0.2 s each way, where they took about 3 s; 128,000 take about a second.

**Unchanged.** Every diagram `from_circuit` builds is read back as before: 2,000 random circuits of the supported
gates (1 to 5 qubits, up to 40 gates) came back as the same gates, `VALID` by `adjudicate_equivalence`, before
and after.

**Not done.** A Hadamard edge in a refused place is not turned into an H gate, though it could be. There is no
size limit; the code is linear, about 17 microseconds a gate.

Held by `tests/test_mmlm_zx_refusals.py`. On the extractor as it was, 27 of its 36 tests fail.
