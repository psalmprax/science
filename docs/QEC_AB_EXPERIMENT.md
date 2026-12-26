# QEC A/B experiment: APEDP reference arm

**Date:** 2026-12-07  
**Status:** exploratory matched code-capacity comparison; not a new-code or threshold claim

This working branch adds exact maximum-likelihood code-capacity evaluators for two existing APEDP code families: the Steane CSS code and the Laflamme five-qubit perfect stabilizer code. They provide stronger reproducible A-arm references for the independent constructive-QEC tournament.

## Frozen comparison contract

- Logical payload: (k=3).
- Independent X-component probability per physical qubit: (p_X=10^{-3}).
- Independent Z-component probability per physical qubit: (p_Z=10^{-4}).
- Perfect syndrome measurements.
- Exact maximum-likelihood decoding by syndrome and stabilizer coset.
- No gate, measurement, reset, idle, leakage, crosstalk or hardware-layout noise.

## APEDP's stronger native reference

Three independent Laflamme five-qubit perfect-code blocks:

| Measure | Result |
|---|---:|
| Physical qubits | 15 |
| Logical qubits | 3 |
| (d_X,d_Z) | 3, 3 |
| Exact ML failure per block | (7.5356580960\times10^{-6}) |
| Total failure, three blocks | (2.2606803930\times10^{-5}) |

The independent APEDP exact evaluator exhaustively enumerates all (4^5=1,024) independent X/Z Pauli-component patterns per block, groups errors by measured stabilizer syndrome and stabilizer coset, and applies maximum-likelihood decoding.

For completeness, three independent Steane ([[7,1,3]]) blocks give 21 physical / 3 logical qubits and exact failure (6.3334984991\times10^{-5}) under the same channel. The five-qubit code is therefore the stronger native APEDP code-capacity reference for this particular asymmetric channel.

## Independent constructive arm

The independent constructive search (separate repository and PR) found a generalized Bacon–Shor subsystem-code candidate with 32 physical qubits, 3 logical qubits, exact (d_X=5,d_Z=3), and exact code-capacity failure (5.6605426002\times10^{-6}) under the same idealised channel.

This is approximately **3.99 times lower modelled failure** than the stronger 15-qubit APEDP five-qubit reference, but uses **2.13 times the data-qubit count**. A 21-qubit BBS candidate found in the profile search has failure (1.3504530755\times10^{-4}), worse than the APEDP five-qubit reference despite using more physical qubits. Thus, the currently found BBS profile search has not established an equal-overhead win.

The generalized Bacon–Shor family is established prior art. Candidate-instance novelty remains unassessed. The comparison is a code-capacity trade-off, not a circuit-level or threshold advantage.

## Keep two kinds of evidence separate

APEDP's existing `apedp_dyn/vqc/fault_tolerant_prep.py` search certifies particular Steane logical-zero preparation circuits against its stated single-/pair-fault model. That is a preparation-circuit result. The code-capacity numbers above assume ideal syndrome. Neither establishes repeated-cycle fault tolerance or a threshold.

## Gate before stronger claims

No threshold, circuit-level advantage, hardware performance, independent replication or code novelty is established by this code-capacity test. A candidate must pass a valid repeated-round gauge-extraction circuit, circuit-level fault-model verification, decoder comparison, finite-size scaling and a separate novelty review before it can be considered a better QEC architecture.

## 26 December 2026: geometric code and orientation research

See [the reproducible AXIOM geometric QEC experiment](../benchmarks/qec_duel/geometry/README.md). A bounded cyclic CSS search found an asymmetric 15-data-qubit code that improves on the original five-block reference, but the published symmetric Grassl [[15,3,5]] code is stronger. A separate local-Clifford orientation search improves the published orientation's ideal-syndrome logical failure by a verified factor of at least 2.0217 at the original 10:1 X/Z component bias (same 15 data qubits and three logical qubits). Reverse bias is a negative control. The selected orientation is equivalent to the published stabilizer and more costly to measure than five blocks by weight proxy. No frozen contract or release gate changed; no claim of novelty or circuit-level performance.
