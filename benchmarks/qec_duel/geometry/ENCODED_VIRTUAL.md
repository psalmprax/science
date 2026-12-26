# AXIOM virtual encoded quantum computer — research experiment

**Status:** bounded classical emulation; not physical quantum hardware, a noise threshold, or a claim of quantum advantage. The validated QEC architecture protects three logical qubits with 15 data qubits. This experiment builds and simulates their actual 32,768-complex-amplitude data vector (complex128) using the latest higher-order stabilizer subgroup at APEDP draft commit `85c45e558f1794976ee7bfd411798ca3eb901863`, not merely a classical bit emulator or an eight-dimensional toy disconnected from the code. The run is exploratory and does not change any default, canonical gate, frozen referee, or deployment.

## Code and signed convention

The complete 4,096-element subgroup of the latest selected `higher-order-independent.json` stabilizers is exactly equal to the degree-7 basis in `minimum-y-basis-degree7.json`. Pauli masks represent Hermitian operators `P(x,z)=i^wt(x&z) X^x Z^z`. We set the **actual scheduled check basis** to +1. The source generator eigenvalues then follow from signed products: `[+,+,+,-,-,+,-,-,-,+,+,-]` (the row-space receipts are unsigned). This sign convention defines a valid syndrome-zero code sector, not a claim that arbitrary basis change preserves every generator's sign. Binary nullspace elimination and symplectic Gram–Schmidt derive six actual physical logical operators; the receipt records their masks. All commute with the stabilizers, the three X/Z pairs anticommute only when indexed together, and rank increases from 12 to 18. Projecting onto the 12 check and three logical-Z +1 eigenspaces, then applying logical X products, produces eight codewords. The physical basis is numerically orthonormal, each check stabilizes every codeword, and the explicit logical Pauli actions are independently tested.

## Algorithms and physical amplitudes

Abstract encoded `H_L=(X_L+Z_L)/sqrt(2)`, `S_L` and `T_L` phase projectors, and controlled-X from the physical logical Pauli operators act directly on the 15-qubit data vector. The reference separately applies one- and two-qubit gates by explicit amplitude-pair updates on an 8-element logical vector. The QFT uses abstract controlled-phase gates and encoded CX exchanges, independently compared with the dense discrete Fourier matrix. Grover applies actual encoded projectors and diffusion, independently compared with inversion about mean in the logical reference.

- 20 circuits, 400 logical gate steps compared, including 16 deterministic seeded random circuits with H/S/T/CX. Bell probabilities are half in `000` and `011`; GHZ half in `000` and `111`. Phase interference HSSH sends logical zero to logical one. Non-Clifford T/CNOT combinations preserve complex phase.
- Three-logical-qubit Grover, two iterations, target 5: success probability 0.9453125 (=121/128).
- Three-logical-qubit QFT: all eight basis inputs and one complex superposition compared against the dense Fourier transform.

**These are abstract encoded-state logical gates, not synthesized native fault-tolerant logical H/S/T/CNOT, magic-state distillation, transversal T or a physical gate-count estimate.** Each data-state vector uses 524,288 bytes; the corresponding 3-logical-qubit vector uses 128 bytes, a 4,096-fold representational difference for state alone when known to stay in the code sector. The validation basis itself uses 4,194,304 bytes, and arbitrary physical states are not compressed by that factor. No actual speed, scaling or accelerator benchmark is implied.

## Actual ideal syndrome schedule and error correction

The degree-7 basis's two selected temporal schedules (seeds 261226 and 261234) each have 7 interleaved check-data layers, 84 controlled-Pauli interactions, 126 elementary S/SDG/CX/CZ gates and zero correction CZs. We verify signed product equality of the scheduled and sequential check operators **for every one of the 4,096 computational ancilla branches per schedule**. Controlled-Y is the elementary S†, CX, S decomposition, verified on both control branches. The branch product structure lets ideal ancilla readout for a joint check-eigenstate be evaluated with a 4,096-amplitude ancillary vector and Walsh-Hadamard transform instead of allocating a dense 2^27 data-plus-ancilla statevector. This is exact only under the verified branch product/eigenstate factorization; it is not a general 27-qubit statevector simulator. The actual data vector is also projected by all 12 check measurements in sequence.

All 991 identity/single-/double-weight Pauli cases have distinct ideal syndromes, exactly enumerated over the code's binary symplectic operators. **Every one of these 991 errors is also injected into one chosen non-Clifford encoded test state**, the 12 actual ideal check measurement outcomes sampled, the recovered data vector compared with the original up to global phase, and the ideal factorized ancilla readout checked against the same measured label. This is not exhaustive over all logical input amplitudes, noisy extraction, gate fault patterns, repeated-round threshold, or native recovery circuits. The exact subgroup/quotient algebra applies to the correctable errors on the code sector; the floating-point data-vector replay is a numerical corroboration on the specified state, not a formal end-to-end logical gadget proof.

A coherent sum of two different correctable syndromes is also checked with physical projectors: two equal measurement probabilities and recovery of either projected branch. Negative controls: the wrong correction leaves zero projection onto the code sector; an undetectable logical Pauli has syndrome zero but changes the logical state; duplicate schedule interactions, signed-order mutations and invalid generator rank are rejected. The independent prior noisy-schedule experiments in `ELEMENTARY_TEMPORAL.md` remain separate, not recast here as noisy fault tolerance.

## Reproduction

Use NumPy (tested 2.3.5), no accelerator or additional simulator dependencies. `OPENBLAS_NUM_THREADS=1` is recommended for deterministic small-vector test performance.

```sh
cd benchmarks/qec_duel/geometry
OPENBLAS_NUM_THREADS=1 python encoded_virtual.py
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_encoded_virtual
```

The full numerical receipt is [encoded-virtual.json](encoded-virtual.json), including source file digests, exact logical masks, tolerances, probabilities, syndrome coverage, logical state dimensions and observed local runtime. Elapsed time is descriptive only, not a matched speed benchmark. No QEC code, circuit, or simulator is promoted to production by this experiment.
