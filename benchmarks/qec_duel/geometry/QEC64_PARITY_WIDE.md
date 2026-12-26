# Wide spectator parity extensions T5/T6: exact discovery and optimization

Research extension of APEDP
`9c9d1c766b3fd3f33cb4c4292604e89020b5ca86`. Same 64 allocated data, 12
logical qubits, same independent iid physical component rates pX=.001 and
pZ=.0001, ideal syndrome and code-capacity any-logical failure. The prior
T4 parity extension (mask5123) has exact lower3.546177903197236e-11 and upper
3.615785070491516e-11. The original 63-active cyclic code has conservative
classical X d≥13 and Z d≥7. Attach the original spectator in X basis via
CNOTs spectator→active subset T, preserving k12 and 19 X/33 Z checks. Actual
64 data includes the spectator's independent fault components. No new
physical ancilla allocation is counted; no circuit-extraction or hardware
claim. Established asymmetric CSS/BCH construction, not a foundational
coding-theory novelty claim.

## Exact compressed Z screen

Old 18 X-check syndrome bits and all 12 logical Z characters are grouped
from all 679,121 physical weight≤4 Z errors, including the spectator Z
component. The new extra syndrome bit is parity(T & z_active) xor
z_spectator. Probability units 9999^(4-weight), common factor
9999^60 / 10000^64. For each syndrome select the maximum-mass full logical
class at each new parity.

Exact observed group structure permits a much faster screen:
- Single-class syndrome groups contribute zero.
- 39,711 ambiguous groups have a dominant active weight3 error (mass9999)
  with its spectator-flipped weight4 variant (mass1), all other classes
  unit mass. Both new parity classes always have a dominant available
  mass, so the risk contribution is constant.
- 160,524 all-weight4 syndrome groups have distinct unit-mass logical
  classes. Each group's risk is n_classes−2 plus 1 exactly when all
  labels' extra parity bits agree. Equality is equivalent to T orthogonal
  to the GF2 span of all error-mask differences from a reference mask.
  Canonicalize spans by exact row reduction and accumulate multiplicities.

Thus full risk is fixed274617 units plus compressed span contributions from
66,213 groups (6,237 rank1, 42,336 rank3, 17,640 rank5). All calculations
integer. Independently compare compressed scores to complete sorted
64-coordinate panel on known T1/T2/T4 and 24 seeded T5/T6 masks. C++ parity
screen then evaluates every representative without approximating the
probability weights. Verify actual stabilizer spaces invariant under cyclic
rotation and Frobenius q→2q mod63, fixing spectator. Every T5/T6 subset is
represented by a canonical orbit representative:
18,689 T5 representatives cover all 7,028,847 subsets;
180,069 T6 representatives cover all 67,945,521 subsets.
This search is exact over these two bounded attachment families for Z
truncated ML risk; no claim about all CSS geometries or T≥7.

## Rigorous physical X optimization

Exhaustive Gray enumeration of original 2^30 active X-centralizer words with
actual logical masks, retain nontrivial logical words of active weight≤17.
Counts weight13..17 = 1764, 6300, 7707, 22932, 177660 (216,363 total).
No lower weight logical words (confirmed enumeration). Stabilizer counts
through weight13..17 = 0,0,0,189,0. For spectator X bit1, a prior active X
logical word L becomes (L xor T)|(1<<63), physical weight
wt(L)+|T|−2wt(L&T)+1. Physical words with spectator bit0 retain original
weight≥13. With |T|≤6, any resulting logical word of physical weight≤12
must have original active weight≤17, so exact retained word list suffices
for all relevant new low-weight incidences. Count A8..A12 exactly for each
X-evaluated attachment. No unsupported distance transfer from old code.

An ideal minimum-weight physical X syndrome decoder may fail for error e
of weight w if its selected representative f of weight≤w differs by a
nontrivial logical X word L. For d=wt(L), j=|e∩L| must be ≥ceil(d/2).
Count candidates C(d,j) C(64-d,w-j) for each j; when 2j=d, equal-weight
unordered pairs count once (a failing error maps injectively to its fixed
selected representative). Sum over A_d logical words d≤2w and j, giving
rigorous failure count upper for each w=4,5,6. No failures at w≤3 since
min physical logical weight≥8 for admitted attachments. Add exact physical
Binomial(64,pX) omitted ≥7 tail. This is a conservative union bound for
the minimum-weight decoder, hence an upper bound on optimal ML risk,
not exact X ML aggregate failure.

Exact Z upper is truncated Z risk plus full omitted ≥5 probability.
Combined upper uses independent component channel product success;
combined lower uses truncated Z ML risk alone. The X certificate has an
unavoidable **certificate** term P[Binomial(64,pX)≥7]; this is NOT a lower
bound on true X ML failure. Therefore any candidate whose exact Z upper +
this minimal additive X certificate cannot beat the provisional upper
can be safely pruned for optimizing this specific certified upper.
6,336 T5 and 27,466 T6 such candidates evaluated exhaustively for their X
low-weight incidence; all others pruned by that exact arithmetic.
No claim of minimizing true full ML risk, which may rank candidates
differently.

## Results

| Candidate | Sites | Exact lower | Certified upper |
|---|---|---:|---:|
| Prior T4 |0,1,10,12|3.546177903197236e-11|3.615785070491516e-11|
| Best T5 |0,5,10,18,19|3.4640024627631765e-11|3.533609630057508e-11|
| Best T6 |0,1,3,4,12,19|3.4033872655009414e-11|3.4736047678695095e-11|

Both T5 and T6 upper bounds are strictly below prior T4 lower, not merely
tighter estimates. T6 yields **2.0465% guaranteed reduction** relative to
T4 lower; also ≈4810× below matched earlier prior product-code k12 lower
1.670824108374555e-7 under ideal channel. T5/T6 intervals overlap, so we do
not assert strict T6-over-T5 true ML superiority, only lower certified
upper. The selected T6 exact mask is 528411, full Z min risk integer units
342387, physical X weight8..12 logical counts [0,0,0,12,69], X failure
count uppers weight4=0, weight5=0, weight6=37422. X upper
6.263038452699867e-13, Z omitted tail7.587117843705605e-14.
Actual physical dX=11, radius5 guaranteed; dZ≥7 retained. Independent
full Python 64-coordinate weight≤4 oracle verifies T5/T6 Z minima, and
independent physical split-table enumeration of all 2^31−2^19 nontrivial
X-centralizer words verifies final low-weight count.

Explicit physical X minimum logical witness **9529625762244866176**, sites
[7,12,13,18,24,34,37,43,54,58,63], syndrome0, logical character116. Disjoint
weight5 mask17051776 and weight6 mask9529625762227814400 share X
syndrome4911195313, logical chars200 and188 (XOR116). Minimum-weight decoder
prefers weight5 in this pair; no claim of universal physical weight6
correction.

Actual GTC MultiCSSSector validation on selected 64/12 geometry using
one arbitrary complex logical state, bounded radius3 decoder, exact syndrome
and independent affine amplitude checks; receipt pins source and engine hash.
No dense physical 2^64 or arbitrary encoded full support, no noisy extraction,
no general quantum advantage. Prior hardware/circuit results cannot be
transferred.

## Reproduce

From repository geometry directory using GTC source on PYTHONPATH, NumPy and
g++ supporting OpenMP, run:

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 python qec64_parity_wide.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_qec64_parity_wide
```

All integer component screen and wordlist digests retained in receipt.
Optional `--reuse-artifacts` reuses separately generated component files
(`groups.txt`, `xwords.txt`, `xword-counts.txt`, `screen5.txt`, `screen6.txt`,
`x-candidate-counts.txt`) to verify final aggregation without repeating
the expensive component runs. Default CLI reconstructs all of them fresh.
No remote writes, stage or production changes.

Validation completed on GTC `ee20f2645034045b4de35efb1ecb282289a00a21`,
MultiCSSSector engine SHA256
`290839e4d4eca465d34890f7c56a362f4cff5d8a1b9a1c713243b5c612a755ad`.
352/352 ideal recovery cases (192 singles, 80 doubles, 80 triples) on one
arbitrary 4096-complex-amplitude logical state, max measured infidelity 0,
512 affine amplitude queries and a true undetected logical negative control.
Four focused tests pass (6.18s), including compressed-vs-full exact panel,
independent full selected dictionary oracle, independent reduced-universe
brute general X-pair counting, and direct physical minimum-distance witness.
Entire component screen and final aggregation completed locally.
