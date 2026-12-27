# R5 Independent exact virtual-computation controls

Independent APEDP tests of dormant/multiaxis/nonlinear exact frame backends:
36 fresh mixed 4–6q backend-cases, 1,344 full basis probability comparisons,
432 exact Pauli phase/sign comparisons, and 4,608 sampled labels on nonzero
reference support. All 24 localized small-case certificates were independently
replayed from full original inverse-Z Pauli multiplication, checking signs,
factor support and full binary rank. In 24/48/96q hidden connected CNOT
prefix and CCZ blocks, each 12 nonzero labels and six Pauli queries match
an independent product-and-linear-tail oracle; all 128 samples per case
were on reference support. Exact row-cap fallback checked. These are
structured state results, not arbitrary 96-qubit simulation.

LOOP exact reversible proof admits only X/CX/CNOT/CCX/SWAP and checks
all basis labels up to width8. A coherent unitary equality follows because
these matrices have no basis-dependent phase. A separate local-window
verifier checks sorted non-overlap, exact source support, local permutation
proof and exact global splice reconstruction, so arbitrary unchanged
phase-bearing gates are not incorrectly treated as permutations. Fresh
dirty borrowed-wire cubic/quartic/quintic monomial truth tables and four
random synthesis cases independently replayed using dense exact
basis-state simulation; phase-bearing and different-label controls reject.
Mixed-window mutation also rejected.

Receipts: benchmarks/quantum_compilation/virtual_vqc_r5_*.json.
Scripts: scripts/verify_vqc_r5_charts.py and verify_vqc_r5_reversible.py.
Two new independent verifier tests and four existing R4 batch tests pass.
No general quantum advantage claim or remote publication.
