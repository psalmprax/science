# Circuit-like ZX extraction in MMLM

Status: experimental.

The MMLM ZX adapter now builds an explicit input-to-output graph for the
unconditional unitary subset H, X, Z, S, Sdg, T, Tdg, CX and CZ. The graph
stores one ordered wire per qubit. CNOT is represented by a Z-control spider
and an X-target spider joined by a plain edge; CZ is represented by two
Z-spiders joined by a Hadamard edge.

ZXDiagram.extract_circuit() traverses every input/output wire, reads a Hadamard
edge on a wire as an H gate at that point, identifies paired cross-wire spiders,
builds per-wire event dependencies, and topologically emits gates. to_circuit() returns what this extractor returns and runs no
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

## Found on review and repaired (7 December 2026, the first repair)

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
  (The same day this refusal became a reading: a Hadamard edge is an H gate wherever it is. See the next
  section.)
- *A fractional phase was rounded down:* `add_spider("Z", 0.5, q)` stored no phase. **Now a phase is a whole
  number of eighth-turns or the spider is refused,** at `add_spider` and, for a phase written onto a spider
  afterwards, at `validate`. A spider's qubit is held to the same: a whole number, not `True` and not `0.0`.
- *The wire walk took time that grew with the square of a wire's length.* It is linear now: 32,000 gates on one
  qubit take 0.2 s each way, where they took about 3 s; 128,000 take about a second.

**Unchanged.** Every diagram `from_circuit` builds is read back as before: 2,000 random circuits of the supported
gates (1 to 5 qubits, up to 40 gates) came back as the same gates, `VALID` by `adjudicate_equivalence`, before
and after.

**Not done then, done since:** see the next section.

## Read wherever it is, bounded, and held to its types (7 December 2026)

By Claude Fable 5.2, on the owner's word ("address these"). The repair above had left four points open. Each is
closed for its class, and each was measured against the code of that repair ("before" below).

**1. A Hadamard edge on a wire is an H gate at that point of the wire, wherever it is.** Before a phase, before
an X, before a spider of a CX or a CZ, straight from an input to an output, or last before the output. The
refusal of the first repair became a reading; the H gate `from_circuit` writes (a Hadamard edge into a zero-phase Z
spider) is the same rule.

| 3,000 changed diagrams, seed 20261207 | refused | extracted, and right | extracted, and wrong | another error |
| :--- | ---: | ---: | ---: | ---: |
| as found | 1,877 | 482 | **462** | **179** |
| after the first repair | 2,519 | 481 | 0 | 0 |
| now | 1,800 | 1,200 | 0 | 0 |

- Over 24,000 changed diagrams (eight seeds), before against now: 6,080 that were refused for a Hadamard edge
  are read, each to its own map by the tensor judge; 3,536 that were read are read as the same gates in the same
  order; 14,384 stay refused. None wrong, none ending in another error.
- Wire edges alone flipped at random, which keeps a diagram circuit-like: 6,000 of 6,000 read and right; 18,651
  Hadamard edges came out as 18,651 H gates.
- Larger than the judge can hold (up to 5 qubits and 40 gates, 600 circuits, 9,964 edges flipped): every
  extraction equals the meaning worked out from the circuit, which shares no code with the extractor either.

**2. A diagram has a size limit: `MAX_ZX_SPIDERS = 30,000` spiders** (two boundaries a qubit, one or two spiders
a gate), and at most three edges at a spider. It is checked where a diagram is made, where it grows, where it is
built from a circuit (before one operation is read) and first thing where it is read.

| | before | now |
| :--- | :--- | :--- |
| a circuit of ten million gates | no answer in 8 s | refused in 0.05 s |
| a diagram said to have a billion qubits, at `validate` | no answer in 8 s | refused when it is made |
| 200,000 gates on one wire, there and back | 3.4 s | refused in 0.00 s |
| the largest diagram admitted (30,000 spiders), each call | | at most 0.4 s |

The number is set by time: at the limit, `from_circuit`, `validate` and `extract_circuit` each take at most 0.4 s
as the first call of a fresh process (0.3 s at best of five), under the 0.75 s that counts as a finding in this
repository's reviews. A circuit between 30,000 spiders and whatever fitted in memory used to be read and is
refused now; nothing in the repository builds one (the largest in a test had 20,002).

**3. The state is what `add_spider` and `add_edge` write, or it is refused; and a refusal is brief.** 64 hostile
inputs, each in its own process under a time limit:

| 64 hostile inputs | refused by name | read, as now | read, and refused now | another error | no answer in 8 s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| before | 14 | 2 | 11 | 33 | 4 |
| now | 62 | 2 | | 0 | 0 |

- *Read, and refused now (11):* two were **read wrongly**: a circuit whose operations were a one-shot iterator
  came out as the identity, because they were read once to check them and were empty when the diagram was built.
  Operations are taken from a tuple or a list only. Five had a number of qubits that is no whole number or far
  beyond any diagram (`True`, a number of 5,000 digits). Two had a spider id that is not a whole number. Two were
  read correctly and are over the size limit (200,000 gates, 200,000 qubits: 3.4 s and 3.9 s).
- *Another error:* `TypeError`, `AttributeError`, `ValueError` or `RuntimeError` for a kind that is a list, an
  id that is a text, a record that is `None`, a gate name that is a number, and so on. `validate` now holds every
  field to its type before it compares it, the writing methods check what they are handed, and `from_circuit`
  holds what it reads of a gate to its type.
- *What a refusal says:* four refusals were 3 to 10 million characters long, a 5,000-digit id could not be
  printed at all (`ValueError`), and a value's own `repr` was called. A refusal now shows at most 40 characters
  of a value and never asks it to print itself; the longest of the 64 is 138 characters.

**4. The other project reads as strictly.** `psalmprax/non-neural-program-search`, commit `25b4d64` on its
`stage`: one reader for its three QPhase modules. Of 17 loosely typed operations they had read 11, 11 and 8 as a
gate, and its Z3 referee had called X on "qubit 1.9" equivalent to X on qubit 1. All 17 are refused now, by all
three; 20,000 well-formed operation lists read the same before and after.

**Unchanged.** Every diagram `from_circuit` builds is read back as the same gates in the same order, on the five
largest diagrams admitted and on the 3,536 changed diagrams read before and now.

**Not done.**

- Three forms of spider that `from_circuit` does not write stay refused, though each has a reading in these
  gates: an X spider with a phase other than a half turn (H, the phase, H), a phase on a spider of a CX or a CZ
  (the phase gates beside it), and two X spiders joined by a Hadamard edge (a CZ between Hadamards). Of the 3,000
  changed diagrams above, 369 are refused for one of these, and 314 of those are unitary maps.
- What is not circuit-like stays refused: a spider with more than one cross-wire edge, a wire that branches, a
  pair of spiders whose map is not a unitary. A fractional phase stays refused: no gate of this tier says it.
- The writing methods on a diagram whose containers were replaced raise Python's own errors; `validate` refuses
  such a diagram by name.

Held by `tests/test_mmlm_zx_refusals.py` (122 tests). Of the 121 that can be run on older code, 72 fail on the
first repair and 95 on the extractor as it was; the test of ten million gates is not run there, since it
holds the machine.
