# Constructive QEC Universe — independent prototype

This is an independently installable research prototype. It does not import
APEDP, the APEDP dynamic package, the APEDP referee, or APEDP's VQC
implementation.

The first search universe contains asymmetric products of two odd repetition
codes. For each CSS code it explores bijections between logical code
coordinates and a fixed set of noisy physical sites. The search uses the
code's row/column majority-fault witnesses to rank mutations, then scores
candidate layouts with exact maximum-likelihood code-capacity decoding.

The first experiment is deliberately bounded:

- 15 physical qubits and one logical qubit;
- the two product orientations 3 x 5 and 5 x 3;
- independent, site-dependent X and Z Pauli noise;
- perfect syndrome information;
- exhaustive error-pattern evaluation for the final logical failure rate.

It is not a new abstract code family, a circuit-level fault-tolerance result,
a threshold result, or a hardware performance claim. The first scientific
target is to discover a better noise-tailored realization under heterogeneous
bias, then extend the world generator beyond this product family. The
benchmark's independent evaluator is not part of this package.
