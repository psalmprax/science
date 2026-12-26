# AXIOM QEC geometry follow-up — 26 Dec 2026

Research only. The previous independently verified noise-oriented model is the comparator: [[15,3,5]], 15 data qubits, 3 logical, 12 independent checks, pX=0.001 and pZ=0.0001, independent X/Z components and sites, perfect syndrome. The earlier published Grassl code and three-block APEDP reference remain unchanged. No novelty, hardware, noisy-syndrome, gate threshold or production claim.

## Stronger result

| Measure | Previous selected orientation | New selected configuration |
|---|---:|---:|
| Data/logical qubits | 15/3 | 15/3 |
| Exact Pauli distance | 5 | 5 |
| Ideal logical failure interval | [4.65060606438e-8, 4.65108506857e-8] | **[4.56718580097e-8, 4.56766480516e-8]** |
| Minimum total generator support | 96 (12 x 8) | **84 (12 x 7)** |

Guaranteed logical failure reduction is at least 1.78345% (prior lower bound / candidate upper bound = 1.01815835). The new configuration offers a 12.5% lower stabilizer-support proxy before syndrome-circuit synthesis. It is not a measured 12.5% gate reduction. It is also about 2.05866x lower ideal failure than the original published code orientation and 494.93x lower than the three-five-qubit-block model under this channel. The new stabilizer is derived by nonlocal Clifford maps followed by local axis maps; it is not just the previous orientation, but this does not establish a novel code or new distance record.

## Search and evidence

1. Pairwise axis search of the previous fixed code: 32 restarts, 153,327 distinct evaluations; no verified improvement. All 315 individual CX/CZ moves fail the distance-five check.
2. Ordered two-CX/CZ neighborhood: 99,225 paths, 409 pass the necessary logical-witness filter, 315 return the same stabilizer row space; 89 nontrivial unique configurations checked, five preserve distance at least five. Their raw orientations lose to the previous candidate; local orientation refinement yields the intermediate configuration with upper failure 4.58900391572e-8 and minimum support 84.
3. Expanded exact-distance screen: all 945 two-qubit Pauli symplectic transvections fail the single-move distance condition. All 893,025 ordered two-move paths screened; 1,935 pass the necessary logical-witness filter, 945 are trivial original codes, 945 unique nontrivial row spaces checked, 45 retain distance at least five. Local-axis searches over all 45 and exact tail checks of finalists find the selected upper bound 4.56766480516e-8.
4. A second generation around the intermediate configuration: 893,025 ordered paths, 1,683 pass the witness filter, 945 trivial, 731 unique distance-checked, five admissible. Independently searching their local orientations reaches the identical best exact failure interval. The selected candidate reproduced here is the second-generation finalist. Full weight<=4 refinement of the earlier intermediate orientation did not improve its verified result.

A necessary filter observes each weight<=4 logical error introduced by the first nonlocal move; a second move must send each witness to weight>=5. It is exhaustive over the stated move sets; it does not prune based on noisy sampled distances. All survivors are independently checked using exhaustive enumeration of Pauli errors of weight at most four. The subsequent orientation search is bounded heuristic optimization, **not an exhaustive search over all stabilizers or 6^15 orientations**. Selection uses weight<=3 likelihood mass except for the separately noted full-panel refinement. Exact integer validation of the chosen code enumerates all 123,841 weight<=4 Pauli patterns, bounds omitted mass by 4.79004194444e-12, verifies all 12 generators commute and independently generates their entire 4,096-element subgroup. A weight-five logical witness (integer mask 360590) establishes exact distance five. The minimum support basis is verified by greedy selection in the full binary vector matroid; all 12 generators have support 7 and span the same stabilizer subgroup.

Independent fixed-candidate sensitivity (prior lower divided by new upper): target bias 1.018158x; same 10:1 ratio at pX=.0001 1.018461x; pX=.01 1.006667x with a looser tail bound. At equal pX=pZ=.001 and reversed bias pX=.0001,pZ=.001 the new configuration is worse (guaranteed ratios .944839 and .677087, respectively). Keep the previous candidate for those cases rather than selecting on them post hoc. Next meaningful gate: synthesize fault-tolerant check extraction, optimize hook-error propagation and verify noisy repeated syndrome cycles at matched data+ancilla, gate and delay costs.

## Reproduction

Run in the existing geometry benchmark directory (or an isolated copy with the earlier receipts), with the same Python/NumPy environment as [README](README.md). Commands reproduce separate research receipts:

```sh
python pair_search.py
python clifford_neighborhood.py
python two_moves.py
python neighbor_orient.py
python pauli_geometry.py
python pauli_orient.py
QEC_BASELINE_FILE=neighbor-orients.json QEC_ALL_NEIGHBORS=all-second-neighbors.json QEC_SCREEN_OUT=second-geometry.json QEC_EXACT_FINALISTS=5 python pauli_geometry.py
QEC_NEIGHBOR_FILE=all-second-neighbors.json QEC_ORIENT_OUT=second-orients.json QEC_RESTARTS=16 python neighbor_orient.py
python full_panel_refine.py
python verify_followup.py second-orients.json second-independent.json
python -m unittest discover -s . -p 'test_*.py'
```

Receipts: [pair search](pair-receipt.json), [CX/CZ one-move](neighborhood.json), [two moves](two-moves.json), [intermediate orientations](neighbor-orients.json), [expanded screen](pauli-geometry.json), [45 candidates](all-pauli-neighbors.json), [expanded orientation results](pauli-orients.json), [second-generation screen](second-geometry.json), [second-generation candidates](all-second-neighbors.json), [second-generation orientations](second-orients.json), [full-panel refinement](full-panel-refinement.json), [independent exact final verification](second-independent.json). No frozen APEDP verifier or task contract was changed.
