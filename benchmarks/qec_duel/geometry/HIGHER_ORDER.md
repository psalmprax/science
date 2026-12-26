# Higher-order QEC and noisy extraction audit — 26 Dec 2026

Research only. The previous `FOLLOWUP.md` winner is the comparator, with 15 data qubits, three logical qubits, distance five and minimum stabilizer support 84. No frozen APEDP gate or task is altered.

## Higher-order code search

All 12,285 single weight-three Pauli transvections are distance-rejected. A second screen tries 162,530,550 ordered paths (first weight three, second weight two or three), using an exact necessary filter from low-weight logical witnesses. 46,215 paths survive the necessary filter, including 12,285 trivial originals; 33,781 unique nontrivial row spaces are then checked and 19 retain distance at least five. Bounded local orientation search (116,419 evaluations across the 19 candidates) plus exact independent integer Pauli mass verification produces the new winner:

| Measure | Previous winner | Higher-order winner |
|---|---:|---:|
| Data/logical qubits | 15/3 | 15/3 |
| Pauli distance | 5 | 5 |
| Minimum generator support | 84 | 84 |
| Logical failure, perfect syndrome, pX=.001 pZ=.0001 | [4.56718580097e-8, 4.56766480516e-8] | **[4.17706053265e-08, 4.17753953685e-8]** |

Guaranteed reduction against the previous winner: 8.53143% (ratio 1.09327). Exact independent evaluator covers all 123,841 weight<=4 Pauli patterns, omitted mass at most 4.79004194444e-12; rank, commutation and an explicit weight-five logical witness independently establish exact distance five. Sensitivity compares the fixed configurations: lower 10:1 noise 1.09637x, higher 10:1 noise 1.06558x, equal noise 1.00785x, and reverse bias 1.22306x. These compare the two most recent configurations, not universal superiority, and do not imply a new code family.

## Ideal syndrome circuits and gate faults

Minimum generator support is certified by enumerating the full 4,096-element stabilizer subgroup. A binary matroid-rank-cut selection balances check degrees: all 12 chosen generators weight 7 and max data degree 6, meeting the degree lower bound. CP-SAT with all-different interaction times and anticommuting order parity finds a **seven-layer schedule with zero ancilla compensation CZs**; the earlier 96-support orientation needs at least eight layers in the same direct-check architecture and a parity-zero schedule achieves eight. Both latest configurations achieve seven. The independent signed-Pauli tableau compares all 54 generators for exact ideal Clifford equivalence up to global phase. This is data-check entangling layer count, not complete preparation/readout/fault-tolerant circuit depth.

A separate equal-budget portfolio (20 distinct feasible schedules per code) audits one controlled-Pauli gate fault at a time. At each gate enumerate all 15 nonidentity two-qubit Pauli faults; compare exact conditional decoder ambiguity, and separately grant a perfect final syndrome. The earlier 96-support reference has three irrecoverable patterns out of 1,440 under the restricted perfect-final-syndrome model. The two 84-support configurations have zero out of 1,260. Independent forward replay of all patterns agrees with suffix propagation. With observed noisy check readout only, the three configurations still have 648, 579 and 570 failures respectively in the enumerated model. Bracket flags can reduce observed-only ambiguity while using 12 extra ancillas and 24 extra controlled gates; the selected higher-order code has 446 observed-only failures in 1,620 flagged patterns, not zero. Single-fault + perfect terminal syndrome is not full fault tolerance.

## Two noisy extraction rounds

A separate model enumerates all independent location faults of order 0,1,2 at distinct physical locations, with uniform nonidentity Pauli types after ideal controlled-Pauli gates, idle and ancilla-preparation locations, initial data errors and classical readout flips. Two complete syndrome rounds, no recovery circuit noise, fresh ancillas, and identical per-location probability p; conditional MAP over the enumerated channel. Add the exact binomial tail of order >=3 to give a rigorous interval, not a Monte Carlo estimate. The two latest circuits each have 273 locations, 2,787 single-event patterns and 3,864,408 distinct-location two-event patterns. Independent forward signed-Clifford propagation matched all 1,416 one-round Pauli event masks for the higher-order candidate. One noisy extraction round is not the same test as the two-round model.

At per-location p=1e-5:

| Recovery condition | Previous 84-support | Higher-order 84-support |
|---|---:|---:|
| Observed noisy syndromes only (recovery into original codespace, not logical-only error) | [5.00846705826e-4,5.00850052937e-4] | **[4.82885183366e-4,4.82888530478e-4]** |
| Separately granted perfect terminal syndrome (logical failure) | [2.08354590449e-8,2.41825707079e-8] | [2.22188161551e-8,2.55659278181e-8] |

Observed-only **recovery failure** drops by at least 3.58%; it is not a logical failure rate because residual detectable syndrome is counted as a failure. Both codes have zero single-location ambiguity with perfect terminal syndrome, but the two-fault perfect-terminal intervals overlap and the new point estimate is worse. Do not claim superiority under that condition. The model omits separate single-qubit basis-change faults for controlled Y, correlated cross-site faults, leakage, recovery gate noise, >2 fault enumeration (bounded tail only), hardware noise calibration and decoder deployment. Full threshold/fault-tolerance proof remains open.

## Reproduction

Run in the existing geometry benchmark directory with Python 3.12, NumPy 2.3.5, SciPy and optional OR-Tools CP-SAT (version 9.15.6755 in this experiment). No dependency or runtime gate is added to the main project. CP-SAT schedules are independently checked even if solver scheduling choices vary.

```sh
QEC_BASELINE_FILE=second-orients.json python three_pauli.py
QEC_BASELINE_FILE=second-orients.json python higher_order_pairs.py
QEC_NEIGHBOR_FILE=higher-order-neighbors.json QEC_ORIENT_OUT=higher-order-orients.json QEC_RESTARTS=8 python neighbor_orient.py
python balanced_checks.py
python parity_schedule.py --seconds 25
python reproduce_prior_schedule.py
python signed_schedule.py
python single_fault_audit.py
python optimize_fault_schedule.py
python flag_fault_audit.py
python direct_fault_verify.py
python optimize_new_candidate.py
python repeated_fault_audit.py --candidate higher-order-independent.json
python repeated_forward_verify.py
python -m unittest test_qec_schedule test_higher_order_qec -v
```

Receipts: higher-order search and orientation results, independent capacity and selected schedule (`higher-order-independent.json`), exact balanced basis, ideal signed schedule, one-gate-fault portfolio, flag negative/positive controls, and repeated-fault bounds. All are in this directory. Reported lossless compact receipts preserve full data. No stage promotion or official competition submission.

See [ELEMENTARY_TEMPORAL.md](ELEMENTARY_TEMPORAL.md) for the subsequent elementary-gate and temporal schedule audit.
