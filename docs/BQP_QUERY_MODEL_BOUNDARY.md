# BQP query-model boundary and executable Simon benchmark

## Why this exists

The project must distinguish quantum circuit compilation, quantum-inspired search, classical simulation of quantum circuits, and genuine quantum algorithms. A statevector simulation can verify a circuit's mathematics, but it does not demonstrate BQP runtime performance.

The correct practical target is not "make the project prove P = BQP." The established containments include P ⊆ BPP ⊆ BQP. Whether BPP equals BQP, and therefore whether P is strictly smaller than BQP, remains open. Equality P = BQP would mean every polynomial-time bounded-error quantum decision problem also has a deterministic polynomial-time classical algorithm; it is not something a software project can promise to engineer.

## A concrete verified quantum algorithm

Simon’s hidden-period problem is a standard oracle/query model with:
- quantum algorithm using O(n) oracle queries;
- classical randomized algorithms requiring Omega(2^(n/2)) oracle queries for bounded-error success.

This gives a rigorous query-complexity separation under the black-box promise. It is not an unrelativized P versus BQP proof. The project implements the circuit using its canonical Circuit IR and StatevectorBackend, independently checks the reversible QROM truth table on every small input/output basis pair, verifies the recovered period and clean work ancillas, and compares it with a classical birthday-search baseline that sees only point queries.

## Oracle family and the correction from the first prototype

The oracle is now a random injective labelling of the cosets of a nonzero XOR period. It is constructed by a CNOT quotient transform and a reversible QROM implemented with X, CX and CCX gates; work ancillas are uncomputed. This is a genuine random two-to-one Simon-function family.

An earlier pre-execution prototype used a linear map f(x)=Ax. That restricted family can be solved classically with O(n) queries by exploiting linearity, so it did not justify the standard Simon lower bound. It was superseded before a benchmark result was produced. The current benchmark randomises the output labels over the 2^(n-1) cosets to remove that special structure.

## Critical fairness condition

The classical algorithm receives only a callable f(x). It must not be handed the output table, hidden period or circuit decomposition. If the classical algorithm sees the explicit oracle description, it can inspect the finite instance and the black-box lower bound no longer applies. This is a query-model experiment: the quantum arm has one application of U_f per circuit shot; the classical arm has one application of f per point query.

## Reproduction

Run:

    python scripts/benchmark_simon_query_separation.py --n-values 3 4 5 6 --repeats 4 --output simon_query_benchmark.json

The report includes success rates, query counts, circuit qubit/gate resources, statevector dimensions and simulator runtime. It does not call simulator runtime a quantum runtime. The reversible QROM oracle itself has exponential size and is only a small-instance realisation.

## Primary references

- Daniel R. Simon, "On the Power of Quantum Computation", SIAM Journal on Computing 26(5), 1474–1483 (1997), DOI: https://doi.org/10.1137/S0097539796298637. Original algorithm and oracle separation.
- Accessible classical query lower-bound proof by Richard Cleve: https://cleve.iqc.uwaterloo.ca/resources/QIC-710-F20/SimonClassicalLB.pdf.
- De Wolf's text on Simon's problem and its query bounds: https://ir.cwi.nl/pub/29317/1907.09415.pdf.
- Complexity-class status: P ⊆ BPP ⊆ BQP, but ordinary BPP versus BQP separation remains open: https://www.cs.purdue.edu/homes/dickeye/quantum-classical-atlas/catalogue.html.
