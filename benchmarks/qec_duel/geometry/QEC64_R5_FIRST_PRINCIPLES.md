# R5: first-principles affine CSS obstruction and exact extraction cost

The original 64-data/12-logical T12 mask 619317511169 remains incumbent.
Independent iid physical X and Z components pX=.001 and pZ=.0001, ideal
syndrome. Its unchanged code-capacity any-logical interval is
[3.271640164072005e-11, 3.285520965238441e-11]. No reference to external
paper or theorem is necessary for the new finite computations.

## Affine trace family: rigorous whole-family elimination

On all 64 points of F2^6 represented as GF(64) using x^6+x+1, construct
binary check rows by evaluating Tr(a x^e), for a in the six coordinate
basis directions plus constant. Sx uses exponents 1,3,5 (rank19);
enlarged Sz uses 1,3,5,7,9,11 (rank34). Gaussian elimination checks
the ranks, commuting checks and complete logical pairings.

Every constant-containing rank33 hyperplane of the enlarged Sz space
gives 12 logical qubits, 8,589,934,591 possibilities. The enlarged
parent has 11 logical qubits but is used ONLY as a coarsening lower
bound: refining logical classes by removing a stabilizer cannot reduce
syndrome-wise sum of masses minus largest class. Independent vectorized
and dictionary enumeration of all 679,121 physical Z errors through
weight4 agree on exact lower 435,141 units ×9999^60/10000^64 =
4.325378411263702e-11, above incumbent upper. All hyperplanes in this
restricted family are excluded without any X-decoder assumption.

## Exterior cubic family: an exhaustive dichotomy, not a rank sample

Let RM2 and RM3 be spaces of multilinear degree≤2/3 Boolean evaluations
on F2^6, of ranks22 and42; they are dual by monomial inner products.
Fix the same Sx rank19 contained in RM2. Consider all Sz=RM2+W,
where W is any 11-dimensional subspace of the 20-dimensional cubic
quotient RM3/RM2. All such codes commute and have 64 data/12 logical
qubits. There are exactly 2,189,425,218,271,613,769,209,626,653,075
choices (Gaussian binomial [20 choose11]_2), not explicitly enumerated.

The cubic inner product pairs complementary triples of the six
coordinates (Hodge star). Thus the X-centralizer cubic quotient is
star(W^perp). Construct all 1,395 decomposable cubic Plucker directions
from binary rank-three row spaces and their 11,160 affine 3-flats.
The constant/linear offsets of the fiber indicators do not change
their cubic leading coefficients, independently verified by Boolean
Mobius inversion. Star permutes these directions, checked on all.
Two cases exhaust every W:

- If star(W^perp) contains a decomposable direction, an affine 3-flat
  truth-table indicator is a nontrivial weight8 logical X (its degree3
  prevents membership in Sx). Its 70 weight4 half-support errors form
  35 disjoint syndrome-sharing pairs with different logical classes.
  Even optimal ideal decoding fails at least one error per pair,
  lower bound 35(.001)^4(.999)^60 = 3.2960769177810886e-11,
  strictly greater than incumbent upper.
- Otherwise W^perp also has no decomposable direction. The exact
  integer Walsh spectrum of the decomposable indicator over all
  2^20 cubic vectors is {-45:166656, -13:468720, 19:357120,
  115:54684, 371:1395, 1395:1}. Maximum nonzero nondecomposable
  coefficient =115. Character orthogonality bounds
  |W ∩ Grassmannian| ≤ floor((1395+511×115)/512)=117.
  Independently enumerate all physical weight≤4 Z errors, with fixed Sx
  syndrome groups: 243,980 groups, 955,080 unordered pairs, risk
  435,141 units if all classes distinct. A difference can be in Sz
  only if in RM3; exact parity check against RM2 verifies each admitted
  pair is two equal mass weight4 patterns whose xor is one of the
  affine 3-flats. All 390,600 potentially merged pairs agree with the
  independent geometric enumeration, exactly 280 per cubic direction.
  A merge increases successful class mass by at most one unit per pair.
  Hence Z risk lower ≥435141−117×280=402381 units =
  3.999738223938217e-11, also strictly above incumbent upper.

This is a rigorous finite obstruction for this fixed-Sx and polynomial
subspace construction only. It does NOT prove optimality of incumbent
or impossibility of alternative stabilizer constructions.

## Positive result: globally minimum direct check support, unchanged code

For the incumbent, exhaustively enumerate all nonzero X stabilizers
(524,287) and Z stabilizers (8,589,934,591). Keep exact weight histograms
and an independent spanning subset for each weight up to maximum original
basis weight, with coefficient masks in original basis. Matroid greedy
on the union of per-weight spans gives globally minimum sum of pure
CSS check support for each axis: no heavier unused check is needed
because original basis already spans at the cap. Bidirectional coefficient
maps prove original and new stabilizer spaces identical; logical masks
and ideal code-capacity error interval are unchanged.

| Metric | Prior basis | Minimum support basis |
|---|---:|---:|
| X direct interactions |381|301|
| Z direct interactions |551|397|
| Total |932|698|
| Largest check support |28|16|
| Maximum combined data degree |31|23|
| Separate X then Z CNOT layers |49 (28+21)|32 (16+16)|

25.11% fewer direct interactions, 34.69% fewer conflict-free CNOT
layers in this implementation. Each CSS axis graph is padded to a
regular bipartite multigraph of degree Delta, decomposed by Delta
perfect matchings. The retained real edges are verified exactly once,
data/ancilla wire disjoint within each layer, and Delta is a lower bound,
so the per-axis color schedule is optimal for its fixed graph.
This is a direct-extraction structure improvement, not a proven noisy
syndrome fault-propagation improvement. Additional ancilla preparation,
measurement, idle noise, couplings and hardware scheduling not timed.

## Reproduction
```sh
python qec64_r5_affine_evaluation.py --output /tmp/affine.json
python qec64_r5_basis_optimization.py --output /tmp/basis.json
python qec64_r5_check_schedule.py /tmp/basis.json --output /tmp/schedule.json
python -m unittest -v test_qec64_r5_affine_basis
```
All three replay receipts are source- or prior-receipt-hash bound. Full
basis enumeration completed locally (~23.27s). Three independent receipt
tests pass. No code replacement, remote publication or broad advantage claim.
