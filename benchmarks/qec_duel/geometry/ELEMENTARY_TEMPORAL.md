# Elementary-gate QEC and temporal extraction redesign — 26 Dec 2026

Research-only follow-up to [HIGHER_ORDER.md](HIGHER_ORDER.md). We preserve both exact [[15,3,5]] stabilizer spaces and their ideal code-capacity results. The latest code remains stronger under the previously declared independent X/Z data channel. This experiment asks whether its actual extraction representation can improve, rather than relabeling the code or comparing different fault models.

## Physical-location model extension

The prior audit treated each controlled-Pauli as one operation. Here every controlled-Y interaction is decomposed into S†, CX, S. Uniform nonidentity Pauli faults are admitted separately after each elementary S/S†, CX and CZ, in addition to the prior idle, fresh ancilla preparation, initial data and classical readout-flip locations. The two rounds use the same generator basis; the interaction order may change. Idle locations are still assessed at the entangling-layer granularity; no additional idle during individual S sublayers, routing, H preparation/measurement decomposition, real timing or recovery-gate noise is assumed. All locations have independent equal probability p. This is a more detailed but still hypothetical channel.

Independent signed-Clifford forward propagation verifies the suffix maps; deleting the separate basis-change locations reproduces the original controlled-Pauli fault distribution exactly. Fault pairs are enumerated only at distinct locations, with exact integer masses for 0/1/2 faults and exact binomial omitted-tail bounds. A truncated channel MAP chooses recovery classes; logical failure is evaluated only if a separate perfect terminal syndrome is granted. Observed-only recovery failure counts residual detectable syndrome too.

## Basis redesign and temporal schedule search

All minimum-weight generator candidates are enumerated from the 4,096-element subgroup (40 candidates of weight seven per code). The binary MILP minimizes total Y entries under rank (valid rank-cut separation), check weight and data-degree constraints. The returned optimal objective and lower bound agree; independent exact verification checks the subgroup, rank, weight, degree and every ideal schedule's signed Clifford action. Solver optimality is limited to this discrete minimum-weight pool, not all conceivable extraction circuits.

A useful tradeoff: maximum data degree six is optimal as a degree metric, but degree seven can retain the same seven entangling layers because each check itself has weight seven. Allowing degree seven yields fewer elementary gates:

| Code | Original Y/check basis | Degree <=6 | Degree <=7 | Elementary gates per round (original -> degree 7) |
|---|---:|---:|---:|---:|
| Preceding distance-five winner | 24 | 20 | 15 | 132 -> 114 |
| Latest higher-order winner | 35 | 24 | 21 | 154 -> 126 |

Each code and basis variant has twenty feasible zero-compensation seven-layer schedules, 400 ordered two-round combinations screened by exact single-fault ambiguity (2,400 combinations total); the best static, prior static and eight first-order finalists are included in exact two-fault adjudication. There are 57 exact finalists across the six portfolios. This is a bounded schedule search, not an exhaustive two-fault score over all 2,400 pairs. The per-channel MAP is recalculated from each truncated distribution; these are not fixed deployed decoder scores.

## Matched-channel results, latest code

A **single** new degree-7 basis and mixed schedule (seeds 261226 then 261234) improves both outcomes on the same p=1e-5 elementary-location channel compared with the prior extraction schedule (seed 261234 repeated). The generator subgroup and exact ideal code capacity do not change; both use 15 data qubits, 12 check ancillas, three encoded logical qubits, seven entangling layers per round, 84 entangling interactions and zero correction CZs.

| Measure | Previous circuit | Redesigned circuit |
|---|---:|---:|
| Elementary gates per round | 154 | 126 |
| Two-round noisy locations | 413 | 357 |
| Single-event patterns | 3,207 | 3,039 |
| Distinct-location two-event patterns | 5,122,518 | 4,598,106 |
| Observed-only recovery failure | [7.537955525e-4, 7.538071724e-4] | [6.962884700e-4, 6.962959696e-4] |
| Logical failure with separate perfect terminal syndrome | [3.635339046e-8, 4.797329380e-8] | [2.485117666e-8, 3.235085025e-8] |

Conservative lower-to-upper comparisons give **7.628% less observed-only recovery failure** and **11.010% less logical failure with perfect terminal syndrome**, at 18.18% fewer elementary operations per round. At p=1e-6 the latter improves by at least 29.61%; at p=1e-4 the terminal-syndrome intervals overlap because the omitted >=3-fault tail is too large. All selected latest schedules retain zero single-location ambiguity with perfect terminal syndrome. The independently propagated 1,542 one-round fault masks agree for each selected schedule. An observed-only-optimized alternative (261230 then 261234) reduces observed-only failure by 8.77%, but its terminal interval overlaps the original, so the two numbers cannot be combined as a joint improvement.

The preceding code also benefits: its best observed-only schedule gives [6.442637852e-4,6.442698691e-4] at p=1e-5, lower than the improved latest code on this channel. Its terminal-optimized schedule gives [2.208455642e-8,2.816848722e-8], overlapping the latest code's terminal interval. Thus the latest code is not universally preferable: ideal data-only capacity favors the latest, while this elementary noisy extraction experiment favors the preceding code for observed-only recovery. No code family novelty or hardware fault-tolerance threshold is established.

## Reproduce

From the geometry benchmark directory, with NumPy, SciPy, optional OR-Tools CP-SAT, and the same prior source receipts:
```sh
python elementary_temporal.py
python minimum_y_basis.py
python minimum_y_basis.py --degree-cap 7
python -m unittest test_elementary_temporal test_minimum_y_basis -v
```
The three JSON receipts preserve the schedule screens, exact finalists, and selected schedule seeds; basis portfolios include every schedule. Hardware-specific heterogeneous/correlated channels, leakage, higher fault orders, noisy recovery operations, actual timing/connectivity, more extraction rounds and a deployed decoder remain outstanding. No stage/default changes or official competition claim.
