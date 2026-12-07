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

The independent constructive search currently has a verified algebraic candidate with 40 physical qubits, 3 logical qubits, (d_X=5,d_Z=4), and code-capacity failure (7.3953594357\times10^{-6}) under the same idealised channel. It uses 1.90 times as many data qubits and is not yet a demonstrated fault-tolerant improvement. See the parallel QEC-X working branch's `docs/qec_discovery_ab.md`.

## Keep two kinds of evidence separate

APEDP's existing `apedp_dyn/vqc/fault_tolerant_prep.py` search certifies a particular Steane logical-zero preparation circuit against its stated single-/pair-fault model. That is a preparation-circuit result. The code-capacity number above assumes perfect syndrome and is not a repeated-cycle threshold result. One does not imply the other.

## Gate before stronger claims

No threshold, circuit-level advantage, hardware performance, independent replication or code novelty is established by this code-capacity test. A candidate must pass a valid repeated-round gauge-extraction circuit, circuit-level fault-model verification, decoder comparison, finite-size scaling and a separate novelty review before it can be considered a better QEC architecture.
