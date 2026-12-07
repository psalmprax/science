# QEC A/B experiment: APEDP reference arm

**Date:** 2026-12-07  
**Status:** exploratory code-capacity reference; not a new-code or threshold claim

This working branch adds `apedp_dyn/vqc/qec_code_capacity.py`, an exact maximum-likelihood code-capacity evaluator for APEDP's existing Steane CSS code. It exists to make the APEDP arm reproducible under the same channel and logical-qubit count as the independent constructive-QEC arm.

## Frozen comparison contract

- Logical payload: (k=3).
- Independent X-component probability per physical qubit: (p_X=10^{-3}).
- Independent Z-component probability per physical qubit: (p_Z=10^{-4}).
- Perfect syndrome measurements.
- Exact maximum-likelihood decoding by syndrome and stabilizer coset.
- No gate, measurement, reset, idle, leakage, crosstalk or hardware-layout noise.

## APEDP arm

The baseline is three independent APEDP Steane ([[7,1,3]]) blocks:

| Measure | Result |
|---|---:|
| Physical qubits | 21 |
| Logical qubits | 3 |
| (d_X,d_Z) | 3, 3 |
| Per-block X logical failure | (2.0902209748\times10^{-5}) |
| Per-block Z logical failure | (2.0990202098\times10^{-7}) |
| Total failure, three blocks | (6.3334984991\times10^{-5}) |

## Independent constructive arm

The independent constructive search (separate repository and PR) found a generalized Bacon–Shor subsystem-code candidate with 32 physical qubits, 3 logical qubits, exact (d_X=5,d_Z=3), and exact code-capacity failure (5.6605426002\times10^{-6}) under the same idealised channel.

This is approximately 11.19 times lower modelled failure at 1.52 times the data-qubit count. A 21-qubit BBS candidate was worse than the APEDP reference under the same channel; therefore no advantage at equal data-qubit overhead has been demonstrated.

The generalized Bacon–Shor family is established prior art. Candidate-instance novelty remains unassessed. The comparison is a code-capacity trade-off, not a circuit-level or threshold advantage.

## Keep two kinds of evidence separate

APEDP's existing `apedp_dyn/vqc/fault_tolerant_prep.py` search certifies a particular Steane logical-zero preparation circuit against its stated single-/pair-fault model. That is a preparation-circuit result. The code-capacity number above assumes ideal syndrome. Neither result establishes repeated-cycle fault tolerance or a threshold.

## Gate before stronger claims

No threshold, circuit-level advantage, hardware performance, independent replication or code novelty is established by this code-capacity test. A candidate must pass a valid repeated-round gauge-extraction circuit, circuit-level fault-model verification, decoder comparison, finite-size scaling and a separate novelty review before it can be considered a better QEC architecture.
