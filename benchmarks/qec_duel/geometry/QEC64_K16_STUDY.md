# 64 data / 16 logical rate/error study

Independent research from APEDP
`1d2b690900c7f71b0b5ab8d8038e92e4a1dc6af0`, GTC
`4e4c4b0665a2116e52fe9109626788a7d5257faa`. Keep the prior 64/12 T12
geometry frozen. Same 64 allocated data, independent per-site physical
X/Z components pX=.001 and pZ=.0001, ideal syndrome and code-capacity
any-logical block failure; no hardware/circuit threshold claim. 16
logicals means 33.3% higher logical capacity and 4 allocated data/logical
vs 64/12's 5.333 (25% fewer data per logical), not an independent
per-logical failure-rate guarantee.

## Candidate construction and exact logical-check search

Prior direct k16 cyclic family best upper was 2.48e-9; instead start from
k17 CSS root pair [0,11] X and [1,6] Z (start,length), classical X distance
≥12, Z≥7. The 63-active code + fixed spectator has independent stabilizer
spaces and paired logical X/Z representatives. Add an X logical check
g=linear combination of old X logical witnesses; remove one paired
logical basis direction and adjust others' Z witnesses to commute with g.
Actual rank/commutation and delta logical pairing verified. This is
established CSS/BCH stabilizer extension, not a foundational novelty claim.

Exact Z4 full 17-bit quotient histogram of 637,393 weight≤4 active Z
patterns: adding a check selector splits each old syndrome's logical
classes by parity(selector & label). Sort class masses descending; for
each prefix of classes, define difference span from leading label. Gain
in decoding success is a sum of nonnegative adjacent-mass differences
times indicator that selector is not orthogonal to that span (telescoping
from first differing parity class). Canonicalize spans and aggregate exact
integer weights. C++ evaluates all 131,071 nonzero 17-bit selectors
exactly. Best selector51, 3,024 ties, new Z risk297023 units; independent
full dictionary oracle with actual 16 logical labels agrees. Initial
code 19 X/29 Z checks inc fixed spectator (rank48), k16.

## Exact X weight enumeration and actual ambiguity lower

Active X centralizer dimension35, dual Z check dimension28. Enumerate
all 2^28 active dual words by independent split-table enumeration,
compute exact binary MacWilliams Krawtchouk transform (verify integer
nonnegative coefficients, totals and inverse transform). Subtract full
actual X stabilizer weight histogram. Initial nontrivial X words:
none below weight12, A12=24570, A14=277200, odd weights absent.
X stabilizer minimum nonzero weight16.

Independently enumerate every actual weight12 active X logical word from
35-row centralizer (split 17+18). For each logical word, all unordered
disjoint weight6/weight6 partners sharing syndrome (C12,6/2). Enumerate
all 11,351,340 such pairs. Dedup participating errors 20,373,465. Group
by actual 28-bit X syndrome: 9,819,768 groups, exact group-size histogram
2:9,146,340; 3:616,140; 4:54,075; 5:3,213. Check pair count exactly equals
sum over C(group_size,2). All wt6 errors in each such group are distinct
logical classes (stabilizer minimum16, difference≤12). No lower-weight
different-logical ambiguity because logical dX12. Exact truncated wt6
ML failing events = sum(group_size−1) =10,553,697. This verifies a
candidate-specific positive X lower bound, not only an upper union bound.

For upper through physical weight7, use existing conservative minweight
error-pair count: for logical difference d and overlap j≥ceil(d/2),
count C(d,j) C(n-d,w-j), divide by2 for equal-weight unordered partners
(2j=d). Multiply by actual A_d, sum over all d≤2w, exact pX weighting;
add omitted ≥8 binomial tail. Replace initial wt6 union count by the
exact ambiguity count (deterministic minimumweight ties among distinct
logical labels yield same group_size−1 failure count). n=63 active
spectator X corrected independently and perfectly in ideal syndrome.
Z4 upper exact truncated min mass plus omitted ≥5 tail. Independent
X/Z component logical success multiplies, so combine respective lower
and upper risk bounds independently.

## Extra spectator attachment (same allocated64 and k16)

Flip spectator into X basis then CNOT spectator→active subset T.
Add X check (1<<63)|T; old active X rows and X logicals unchanged;
Z checks and logical Z witnesses append spectator bit by intersection
parity, fixed spectator Z check removed. Same 64 data/16 logicals,
rank48 (20 X/28 Z). Exact 64-coordinate full-quotient Z4 screen of all
63 one-site and 1,953 two-site subsets; no automorphism pruning on
Z because selected logical check breaks prior symmetry. Top24 by Z
per size get exact physical X centralizer counts using signed dual
parity-extension histogram and MacWilliams.

X centralizer depends only on original active Z stabilizer space,
verified invariant under cyclic/Frobenius rotations. One/two-site
attachments equivalent for X-centralizer weight counts under these
actual automorphisms; old X stabilizer min16 ensures no additional
physical stabilizer through wt14 except new spectator-X row. Subtract
that low row for shortlist. For final selected mask, independent **direct
actual** extended dual histogram and inverse MacWilliams, subtract actual
full physical X stabilizer histogram and verify exact counts. No orbit
assumption for final exact bound. Full independent Z dictionary oracle
on selected actual masks agrees.

Selected T={1,53}, mask9007199254740994, Z units252778. Physical logical
A11=832,A12=24570,A13=20600,A14=277200, no logical wt≤10. Actual dX11,
radius5 guaranteed; dZ≥7. X7 union count conservative. Rigorous X lower
uses old active-only exact wt6 ambiguities with spectator X fault=0:
physical observed X syndrome and logical characters unchanged for those
errors, and their active-only logical differences cannot become trivial
under the new spectator-containing X check. Thus the same 10,553,697
ambiguous failing events remain a valid truncated ML lower with probability
pX^6(1-pX)^58. Full other error classes may increase risk, not invalidate
this lower.

| Candidate | Physical data | Logical | Rigorous block-failure interval |
|---|---:|---:|---|
| Frozen T12 |64|12|[3.271640164072005e-11,3.285520965238441e-11]|
| Initial selector51 |64|16|[3.9496238967061306e-11,4.058540729151395e-11]|
| **Refined T2** |64|16|**[3.508528637298385e-11,3.735888581411239e-11]**|

Refined k16 strictly improves initial k16 (upper below prior initial
lower) but is **strictly worse block failure** than frozen k12
(lower above frozen upper). This is a genuine rate/reliability trade-off:
33.3% more logical qubits with 6.8% or more higher any-logical modeled
block risk. Not a proof all 64/16 codes are worse, nor a hardware or
fault-tolerance threshold. No default or frozen baseline changed.

## Actual compact virtual recovery

Actual GTC MultiCSSCode/MultiCSSSector construction for both candidate masks,
each on one arbitrary complex 65,536-component logical state. Bounded ideal
radius3 decoder; 192 single Pauli,64 sampled doubles,64 triples =320/320
recoveries each; max measured infidelity3.997e-15,512 independent affine
amplitude queries, undetected logical control. Initial basis support524288,
refined support1048576 (outside old 1,000,000 sparse-materialization cap);
compact states only, no dense physical state. The X7/Z4 certificate
requires ideal minimumweight≤7 X decoder and truncated ML Z4, not merely
the compact radius3 test. No physical extraction/gate realization claim.

## Reproduce

From repository geometry directory using GTC source on PYTHONPATH, NumPy,
g++ OpenMP:

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 python qec64_k16_study.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_qec64_k16
```

All source and complete exact arrays/masks/fractions in receipt.
Optional `--reuse-artifacts` verifies aggregation of separately executed
local exact component runs. No hardcoded scratch path in default CLI;
temporary working directory automatically cleaned. No remote writes or
frozen 64/12 changes.
