# Frozen QEC extraction benchmark v1

**Research reference only; not a deployed decoder or hardware certification.** This fixes the single jointly improved extraction circuit reported in [ELEMENTARY_TEMPORAL.md](ELEMENTARY_TEMPORAL.md) at APEDP draft PR #103 commit `85c45e558f1794976ee7bfd411798ca3eb901863` (tree `50612ef9408a5c3059b3ee35a5548c05a5c96030`). This is a retrospective freeze of already observed development evidence, not a pre-registered blind trial or an official acceptance gate.

Machine-readable identity: [qec-extraction-benchmark-v1.json](qec-extraction-benchmark-v1.json), SHA-256 `c2323656d28516258de70fd4ce333f62ee65e1564ce13c1b2a25a483698eb05f`. It includes both complete ordered generator bases, both rounds' exact interaction layers, the source seeds, all six probability bounds and the hashes of 19 input receipts and code files. No reselection or rerunning the MILP/CP-SAT search is needed to reproduce the selected benchmark.

| Fixed condition | Original baseline | New benchmark incumbent |
|---|---:|---:|
| Basis / two-round seeds | Original / 261234, 261234 | Degree-7 / 261226, 261234 |
| Data + check ancilla qubits | 15 + 12 | 15 + 12 |
| Logical qubits / code distance | 3 / 5 | 3 / 5 |
| Entangling layers per round | 7 | 7 |
| Entangling interactions per round | 84 | 84 |
| Elementary operations per round | 154 | 126 |
| Distinct noisy locations (two rounds) | 413 | 357 |
| Single-event patterns | 3,207 | 3,039 |
| Distinct-location two-event patterns | 5,122,518 | 4,598,106 |
| Observed-only failure at p=1e-5 | [7.537955525e-4, 7.538071724e-4] | [6.962884700e-4, 6.962959696e-4] |
| Logical failure with separate perfect terminal syndrome at p=1e-5 | [3.635339046e-8, 4.797329380e-8] | [2.485117666e-8, 3.235085025e-8] |

The same physical-location channel is used across the two circuits: IID equal probability per modeled elementary location; nonidentity Pauli faults uniformly sampled on each gate or idle/preparation support and independent readout flips. Exact 0/1/2-fault masses and a binomial bound on omitted higher orders produce the intervals. The terminal-syndrome mode grants additional perfect information unavailable to the observed-only mode. Conservative improvements are about 7.628% observed-only and 11.010% perfect-terminal at p=1e-5. At p=1e-4 the perfect-terminal intervals overlap. No claim follows that the benchmark wins under every channel, every code or every circuit realization.

## Replay

From this directory with NumPy and SciPy installed (source environment: NumPy 2.3.5 / SciPy 1.17.0; OR-Tools is needed for search, not fixed-arm replay):

```sh
python replay_qec_extraction_benchmark.py
python -m unittest test_qec_extraction_benchmark -v
```

The opt-in replay checks the fixed manifest digest, all evidence/code hashes, exact equality with the source basis and schedule receipts, same 4,096-element commuting stabilizer space, all 54 signed-Pauli tableau generators, and separate forward fault propagation for both rounds. It recomputes exact distinct-location fault masses and compares every integer count and binary64 bound against the pinned receipts, including zero terminal first-order ambiguity. Hash mutation, changed bound, channel mismatch, and overlapping-interval controls must reject. The source code's assert-based checks require normal Python (not `-O`). Success certifies this reproducible benchmark only.

## Rules for later candidates

Compare against this fixed new incumbent rather than the older baseline. Keep the same subgroup, code dimensions, seven entangling layers, 84 interactions, two rounds and zero correction CZs for this particular matched benchmark. Never silently replace the manifest, change the seeds or alter the denominator. A proposal may claim **joint interval improvement** only when the *same* circuit has upper bounds below this incumbent's lower bounds in both recovery modes at p=1e-5, with no increase in elementary operations or fault locations and with the independent exact ideal verification intact. Overlap is inconclusive, and metrics from different proposals cannot be combined. If exploring different resource or channel budgets, create a separately labeled benchmark version with a new manifest rather than rewriting the reference.

The data-only capacity result remains a separate experiment, and the preceding code is better on observed-only recovery in this particular extraction model. Actual hardware timing/connectivity, heterogeneous/correlated faults, leakage, noisy recovery operations, additional idle between basis-change sublayers, more extraction rounds, a deployed decoder and independent hardware evaluation are outside this model. No CI default, published research threshold, governance gate, production code, or official quantum competition submission is changed.
