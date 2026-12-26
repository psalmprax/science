# Exact minimum-support cyclic CSS extraction basis and combined schedule

The code, logical witnesses and data-only benchmark are unchanged from the selected cyclic CSS receipt in APEDP `b26f364fdae2279a83d8b19e87948097464aaeb1`. This study changes only the independent CSS generator basis and direct check-data CNOT ordering. It is not a hardware connectivity or fault-tolerance certificate.

## Exact support reduction

The original 19 X and 44 Z generators (including a Z spectator check) have 393 and 489 total supports respectively. Enumerate the complete 524,288-element X-check subgroup, then exact rank-matroid greedy selection by weight; every nonzero X stabilizer has weight at least 15 and 19 weight-15 independent checks exist. X support therefore reaches the exact minimum 285.

For Z, the 63-active-coordinate classical root-distance bound in the cyclic certificate rules out all nonzero weight<8 Z stabilizers. Exhaustively enumerate all 595,665 weight-four active masks; group by their X-check syndrome **and selected logical-X character**. Two equal-signature distinct masks are disjoint, or their XOR would contradict the root distance lower bound. Pairing within each group yields 553,455 pairs and precisely 15,813 distinct weight-eight Z stabilizers. Their span has rank 43, so choose 43 independent weight-eight active rows and the weight-one spectator row. This attains exact Z support minimum 345. Explicit GF(2) full-rank and union-rank checks preserve both original subgroups and their commutation.

| Measure | Original | Greedy minimum support | Balanced minimum support |
|---|---:|---:|---:|
| X direct interactions | 393 | 285 | 285 |
| Z direct interactions | 489 | 345 | 345 |
| Combined | 882 | **630** | **630** |
| Max X / Z data degrees | 13 / 27 | 8 / 17 | 6 / 6 |
| Separate X then Z CNOT-layer lower bound | 27+27=54 | 15+17=32 | 15+8=23 |

The support reduction is 28.57% and exact for **direct CSS check measurement** (not arbitrary mixed-check gadgets or mediated parity circuits). The balanced construction uses seeded minimum-weight basis selection minimizing data degrees; both bounds attained, but no claim degree six is itself globally minimal for X (degree five not excluded). For either axis, bipartite edge coloring can attain max(check weight, data degree) layers. Actual schedule for balanced and greedy arms is included in the separate noisy extraction study.

## Combined X/Z layers

It is possible to reduce CNOT-layer count further by interleaving the two axes. Each opposite-axis shared data interaction swaps two CNOTs with an ancillary cross-CNOT correction. Since CSS checks commute, the number of shared data sites is even. For each cross-axis check pair, impose even order-inversion parity relative to the separated X-then-Z reference; also enforce every layer uses each data/ancilla wire at most once. CP-SAT found admissible schedules at depths 21, 19, 17 and **15**. A check of weight 15 requires at least 15 direct-check CNOT layers, so this is a lower-bound-attaining ideal schedule within this architecture. Each has 630 interactions and zero additional ancilla cross-CNOTs. To avoid a weak baseline, the same combined parity solver was applied to the previous unequal-block code, attaining its 19-layer lower bound with 223 interactions and zero cross-CNOTs. Independent conjugation of all 254 binary X/Z Pauli generators on the 127 data+ancilla wires verifies the actual CNOT Clifford equality to the separated reference. A schedule with a duplicate interaction fails the checker.

The combined schedule is a layer-count result, not a gate noise result. It may keep more ancillas live across layers than a separated schedule. Preparation, measurement, active idle costs, hook propagation, and noisy decoder performance are assessed separately. It requires up to 63 check ancillas on top of the 64 allocated data coordinates; it is not a 64-total-qubit hardware circuit.

## Replay

From the geometry directory with NumPy and optional OR-Tools CP-SAT 9.15.6755:
```sh
python cyclic_extraction_basis.py --greedy
python cyclic_extraction_basis.py
python cyclic_interleave_schedule.py --seconds 12
python cyclic_interleave_schedule.py --incumbent --seconds 12
python -m unittest test_cyclic_extraction_basis -v
```
The two basis receipts preserve exact masks, minima, and rank/degree counts. The schedule receipt preserves the actual four schedules and independent proof results; solver time and chosen schedules can vary on replay. The new files are research sidecars, leaving previously frozen source receipts and runtime defaults intact.
