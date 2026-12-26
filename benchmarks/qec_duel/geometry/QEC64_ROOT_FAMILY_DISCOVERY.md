# Expanded cyclic root-family QEC discovery and independent exact risk tightening

Research-only. This follows the earlier [cyclic candidate](QEC64_CYCLIC_DISCOVERY.md) and [equation comparison ledger](QEC_EQUATION_COMPARISON_LEDGER.md) at APEDP source `aab065c2b8dfabc96e9dd1ca5919216f588310af`. Use the same allocation of 64 data coordinates (63 active + one fixed spectator), one protected logical qubit, independent site X/Z error probabilities and perfect stabilizer syndrome. Neither the old 64/1 noisy extraction circuit nor any prior 15/3 benchmark is replaced.

## Broadened exact search

Generate all 13 binary cyclotomic cosets modulo 63 using GF(64) arithmetic modulo x^6+x+1. Enumerate closures of consecutive root intervals with certified X classical distance >=13 and Z classical distance >=7. Retain dual-containing-compatible CSS pairs (disjoint from the negative other root set, total check rank <=62). The 16 admissible interval pairs reduce to eight under coordinate inversion, which bijectively preserves all weights and the iid-model score. This is exhaustive **within the specified root-interval family and distance filter**, not all binary CSS or all codes.

For every family construct dual check spaces and its logical X quotient. Evaluate all **8,384 nonzero quotient characters** across the eight families, reducing to one logical by adding the kernel's Z checks (plus spectator Z). For each family, enumerate all 637,393 weight<=4 active Z masks. Equal syndrome groups have no distinct lower-weight (<=3) collision because their sum would contradict dZ>=7. A single weight-three event dominates all weight-four alternatives at pZ=.0001 (verified group sizes). Groups entirely at weight four share equal probabilities. Thus exact losing weight-four counts across selectors are sufficient for truncated MAP risk. Use packed syndrome and quotient character, relative character-XOR histograms for pairs/lower-weight anchors, and normalized larger groups for efficient exact evaluation of every selector.

The selected root intervals are X start 59 length 13 (wrap modulo 63), Z start 17 length 6; initial logical count three, selected quotient character 1. Generator polynomials follow from the verified root closure; independent binary rank and commutation checks plus exact logical witnesses establish 23 X and 40 Z stabilizers including spectator, one logical qubit. **No Z logical ambiguity appears among all 637,393 weight<=4 errors.** Under the conservative X distance-14 certificate and the exact binomial tails, total ideal failure upper bound is 5.967620668115825e-13, already strictly below the old lower bound 1.0120907142983219e-11 by at least 16.96×.

A separate [CNOT shear study](QEC64_SHEAR_SEARCH.md) found a smaller improvement over the *previous* cyclic code (6.23% guaranteed) but is not the selected winner of this expanded search.

## Tightened exact bounds and independently verified distances

For the selected code, enumerate the complete logical X coset (8,388,608 words). It has exact minimum weight 14 and 108 weight-14 logical words. Every *opposite-logical-class* pair of errors of each weight <=7 must be two disjoint weight-seven masks whose XOR is a weight-14 logical word. Enumerate every seven-subset of every minimum logical word, deduplicate actual masks, group by exact check syndrome and logical character. This captures all 370,656 ambiguous weight-seven error masks and 185,328 exact losing weight-seven decisions. All weights <=6 are correctly decoded. Include the exact binomial omitted X weight>=8 tail.

For Z, independently enumerate all 7,028,847 weight-five masks. Every <=4 error syndrome class is unambiguous. The maximum number of weight-five patterns in any syndrome group is seven, far below the probability odds of one weight-four event at pZ=.0001 (9,999). Exact MAP mass through weight five therefore reduces to comparing same-weight class counts with lower-weight class preference. There are exactly 1,032,858 failing weight-five patterns. The omitted Z tail is weight>=6. A zero-syndrome weight-nine logical Z word (mask 576460753645641767) certifies Z distance at most nine; zero ambiguity through weight four certifies distance at least nine. Thus **actual X/Z logical distances are 14/9**, overall distance nine.

A separate C++ verifier uses Gray-code X coset enumeration, direct set grouping and independent recursive Z enumeration, not the NumPy histogram or family search code, and reproduces all counts, both distance witnesses and the maximum ambiguity-group size. Exact numerator/denominator arithmetic then combines X and Z failure bounds via independence.

| Matched allocated-64 / one-logical ideal data channel pX=.001 pZ=.0001 | Failure |
|---|---:|
| Original balanced 8×8 Shor-type reference | 2.935970664282693e-10 (exact) |
| Previous cyclic code | [1.012090714298322e-11, 1.019454479508523e-11] |
| New cyclic candidate (tightened) | **[1.044407461636149e-14, 1.419977014184498e-14]** |

Even the upper bound is **712.75148× lower** than the previous cyclic lower bound. This is a conservative interval separation, not a Monte Carlo rate or a claim about hardware-level logical errors. Sensitivity reuses exact count and binomial-tail equations at the five previously declared channels (each pZ small enough that lower weight always dominates the maximum weight-five class mass). Guaranteed previous-lower/new-upper ratios: 712.75× target, 1871.11× lower 10:1, 128.65× higher 10:1, 92.34× equal, and 92.34× reverse. The concentrated ideal channel improvements do not establish superiority over untested quantum codes or real circuit-level extraction noise.

## Actual compact virtual validation

Use the existing AXIOM-GTC generic CSS affine sector and bounded Pauli recovery at commit `fc92e33e0c4e0645009e5d03c9249d63c7413e76`. Instantiate the actual selected 64-allocated/one-logical stabilizer masks and logical witnesses. All 192 single-site X/Y/Z Pauli errors and 64 seeded weight-three Pauli tests (256/256) recover the same phase-bearing logical state under ideal syndrome. Both syndrome-invisible logical witnesses change it, as required. 512 direct logical-branch amplitude queries match independent analytic scaling to 5.43e-20.

The new basis support is 8,388,608, above the existing 1,000,000-entry sparse output cap; a general two-branch superposition would require 16,777,216 entries. We therefore use the actual compact sector's two logical amplitudes and Pauli frame, not a bypass of the cap or materialized full sparse/MPS state. The previous native committed binary pins the old cyclic geometry; this research uses the generic Python code-sector entry point with the new masks. The 256 ideal decoder tests use the radius-three lookup, not a complete maximum-likelihood physical decoder for the weight-seven/weight-five analytic bounds.

## Replay

From the geometry directory with AXIOM-GTC pinned source and NumPy 2.3.5:
```sh
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python qec64_root_family_search.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python qec64_root_tightening.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest test_qec64_root_search -v
```
The optional C++ verifier compiles in the test's temporary directory; no build output is committed or required for the Python path. Receipts: [complete root family score](qec64-root-family-search.json), [exact tighter rational bounds and sensitivity](qec64-root-tightening.json), and [independent verifier counts](qec64-root-independent.json). The selected candidate's new, potentially denser checks must be evaluated for actual extraction depth, gate/idle/readout noise, multi-fault circuit decoding and hardware costs before considering replacement of the prior noisy-extraction benchmark. No production, hardware or competition claim.
