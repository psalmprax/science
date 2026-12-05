# BQP query-model boundary and executable Simon benchmark

## Why this exists

The project must distinguish quantum circuit compilation, quantum-inspired search, classical simulation of quantum circuits, and genuine quantum algorithms. A statevector simulation can verify a circuit's mathematics, but it does not demonstrate BQP runtime performance.

The correct practical target is not "make the project prove P = BQP." The established containments include P ⊆ BPP ⊆ BQP. Whether BPP equals BQP, and therefore whether P is strictly smaller than BQP, remains open. Equality P = BQP would mean every polynomial-time bounded-error quantum decision problem also has a deterministic polynomial-time classical algorithm; it is not something a software project can promise to engineer.

## A concrete verified quantum algorithm

Simon’s hidden-period problem is a standard oracle/query model with:
- quantum algorithm using O(n) oracle queries;
- classical randomized algorithms requiring Omega(2^(n/2)) oracle queries for bounded-error success.

This gives a rigorous query-complexity separation under the black-box promise. It is not an unrelativized P versus BQP proof. The project implements the circuit using its canonical Circuit IR and StatevectorBackend, independently verifies the recovered period, and compares it with a classical birthday-search baseline that sees only point queries.

## Critical fairness condition

The classical algorithm receives only a callable f(x). It must not be handed the matrix A or the oracle circuit decomposition. If the classical algorithm sees the explicit linear map, it can solve the finite linear algebra instance directly, and the query lower bound no longer applies. This is a query-model experiment: the quantum arm has one application of U_f per circuit shot; the classical arm has one application of f per point query.

## Reproduction

Run:

    python scripts/benchmark_simon_query_separation.py --n-values 4 6 8 10 --repeats 8 --output simon_query_benchmark.json

The report includes success rates, query counts, circuit qubit/gate resources, statevector dimensions and simulator runtime. It does not call simulator runtime a quantum runtime.

## Primary references

- Daniel R. Simon, "On the Power of Quantum Computation", SIAM Journal on Computing 26(5), 1474–1483 (1997), DOI: https://doi.org/10.1137/S0097539796298637. Original algorithm and oracle separation.
- Accessible classical query lower-bound proof by Richard Cleve: https://cleve.iqc.uwaterloo.ca/resources/QIC-710-F20/SimonClassicalLB.pdf.
- De Wolf's text on Simon's problem and its query bounds: https://ir.cwi.nl/pub/29317/1907.09415.pdf.
- Complexity-class status: P ⊆ BPP ⊆ BQP, but ordinary BPP versus BQP separation remains open: https://www.cs.purdue.edu/homes/dickeye/quantum-classical-atlas/catalogue.html.
