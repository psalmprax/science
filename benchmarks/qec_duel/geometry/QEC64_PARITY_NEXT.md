# Discovery → optimization: bounded joint T7/T8 attachment search

Research extension of APEDP
`dfe0132724b260a8ea4865e426750bdf512443d8`. Prior T6 attachment mask528411
has exact any-logical failure interval [3.4033872655009414e-11,
3.4736047678695095e-11] for independent physical X/Z components
pX=.001 and pZ=.0001, ideal syndrome and code-capacity decoding. Same 64
allocated data, k12, 19 X and33 Z checks. Search wider X-basis spectator
CNOT attachments from original underlying 63-active code; no transfer of
old X radius, prior noisy extraction guarantees, or hardware threshold.
Established CSS/BCH and parity construction; this is a bounded optimization
of instances and certificates, not a foundational novelty claim.

## Exact compressed Z screen and bounded adaptive search

Reuse prior exact parity-span formulation (not Monte Carlo scoring). All
679,121 physical Z errors of weight≤4, including spectator, grouped by
original X syndrome and all 12 logical labels; extra X check adds parity
(T & z_active) xor z_spectator. Probability units 9999^(4-weight), common
factor 9999^60 / 10000^64. Single-class groups contribute zero; ambiguous
dominant weight3 groups with their weight4 spectator variants have constant
risk; all-weight4 groups contribute n_classes−2 plus one iff all error
labels agree on extra parity, equivalently T orthogonal to the span of
error-mask differences. Independently re-verify compressed result against
full sorted integer quotient panel for prior controls and 24 seeded T7/T8
masks. Fixed274617 units, 66,213 compressed span groups. Complete selected
64-coordinate Python dictionary oracle also agrees, all 12 logical bits.

Verified cyclic/Frobenius coordinate automorphisms preserve both actual base
stabilizer spaces (spectator fixed), so canonicalize candidate sets under
these actual permutations. **Not exhaustive** over all T7/T8 subsets.

1. Extend top 2,048 Z-ranked T6 orbit representatives by one site; add
   50,000 seeded random T7 subsets (deterministic mt19937_64 search seed
   261231+size). Two rounds of one-site swaps around top 128 exact Z-scored
   candidates. 185,737 distinct T7 representatives.
2. Analogous T8 search extends top 2,048 scored T7 parents, adds 50,000 seeded
   random T8, and two local Z-ranked swap rounds. 184,113 distinct T8
   representatives.
3. All 121,340 T8 candidates whose Z upper plus minimum possible X
   certificate term could beat the prior lower received exact physical X
   low-word incidence counts. Others excluded from strict improvement
   under this particular bound. All screened T7 candidates' minimum
   possible certified upper≥3.424617115653327e-11, above prior lower,
   so none can prove a strict gain with this certificate. This does not
   rule out better true ML risk or unscreened masks.
4. Final joint refinement around top 128 *joint X/Z certificate* candidates
   (rather than Z-only) adds 38,387 genuinely new T8 orbit reps. All 988
   whose Z+minimum X certificate could improve current best are X-counted.
   Best new upper3.396670928115957e-11, worse than selected earlier upper.
   Total T8 222,500 distinct exact Z-scored representatives.

## Exact physical X proof, radius and risk

Exhaustive Gray traversal of original 2^30 active X-centralizer words with
actual 12-bit logical labels. Retain all nontrivial logical words of active
weights13..19: counts 1,764;6,300;7,707;22,932;177,660;454,020;352,800.
No logical lower weights verified by full traversal. Total retained
1,023,183. Old stabilizer words of those weights: only 189 weight16.
For spectator-X=1, active logical word L becomes (L xor T)|(1<<63),
physical weight wt(L)+|T|−2wt(L&T)+1; with spectator-X=0 unchanged.
Therefore any physical weight≤12 logical X word in |T|≤8 must already
have active weight≤19. Exact incidence count A6..A12 from this entire
retained list for each admitted candidate. For each physical error weight
w=3,4,5,6 and nontrivial logical word weight d≤2w, count possible error
partners f=e xor L with wt(f)≤w. If j=wt(e∩L), j≥ceil(d/2):
number C(d,j) C(64-d,w-j). Divide by2 when 2j=d (equal-weight unordered
pair); each failing error maps injectively to a pair containing its fixed
selected minimum-weight representative. Sum over d,j and A_d. Then add
exact P[Binomial(64,pX)≥7]. No failure wt≤2 because physical min logical
weight≥6 for all admitted T≤8. This conservative union bound upper-bounds
ideal minimum-weight X decoder risk, and hence ML risk, not exact X
aggregate failure. Its binomial ≥7 term is a **minimum value of the
certificate**, not a lower bound on true ML failure; screening/pruning
claims apply only to this certificate. Exact Z upper includes omitted ≥5
mass; independent component success product gives total upper, exact
truncated Z risk alone is a lower bound.

## Selected result

T8 mask137441055771, active sites **[0,1,3,4,10,12,21,37]**.
Z full-quotient min mass334540 units. Physical X logical counts
A6..A12=[0,0,0,0,0,10,73]; failure-count upper for wt3..6=[0,0,0,38346].
X upper6.271757525188714e-13. Z omitted mass7.587117843705605e-14.
Independent split-table enumeration of all 2^31−2^19 nontrivial physical
X-centralizer words confirms zero wt≤10, 10 wt11, 73 wt12. Actual dX=11,
radius5 guaranteed; dZ≥7. Minimum witness **10953041820350750784**,
logical char291, syndrome0. Disjoint wt5 mask554050854976 and wt6 mask
10953041266299895808 have same X syndrome8368726724 but different logical
characters2835 and2608 (XOR291). Thus wt6 not universally correctable.

| Candidate | Rigorous total failure interval |
|---|---|
| Prior T6 |[3.4033872655009414e-11,3.4736047678695095e-11]|
| Selected T8 |[3.325386699263363e-11,3.3956913923568654e-11]|

The selected upper is strictly below prior lower by about 0.226%. Full
exact lower numerator and upper fraction in receipt. Best joint refinement
candidate upper3.396670928115957e-11, not promoted. This is a small
strict improvement at same 64/12 budget in the specified ideal biased
data-noise model (also ~4,900× below older matched product-block k12
reference lower), not general ML superiority across all T8 masks, a
higher-rate quantum breakthrough, arbitrary circuit-noise/hardware
improvement, or a full quantum language model.

Actual GTC MultiCSSSector used on selected geometry with arbitrary
4096-component logical state and ideal radius3 decoder; receipt includes
source digest, independent ideal recovery and affine amplitude results.
No dense physical state, hardware syndrome extraction or fault-tolerant
logical gadget claimed. The previous QEC noisy extraction experiments
cannot be inherited automatically by this geometry.

## Reproduce

From repository geometry directory using GTC source on PYTHONPATH, NumPy
and g++ (OpenMP):

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 python qec64_parity_next.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_qec64_parity_next
```

Default CLI rebuilds prior exact T6 Z seed panel, all adaptive/joint screens
and exact X wordlist/counts. Optional `--reuse-artifacts` plus
`--prior-artifacts` verify aggregation from separately run exact component
files; all ranked digests retained. No remote writes or default/production
changes.

Validation completed on GTC `ee20f2645034045b4de35efb1ecb282289a00a21`,
MultiCSSSector engine SHA256
`290839e4d4eca465d34890f7c56a362f4cff5d8a1b9a1c713243b5c612a755ad`.
352/352 ideal recovery cases (192 singles,80 doubles,80 triples), max
measured infidelity 0,512 independent affine amplitude queries and a true
undetectable logical negative control. Four focused tests pass in 5.88s:
compressed/full score equality, independent full selected quotient oracle,
reduced-universe brute general X-pair coefficients and exact direct witness,
bounded panel and negative joint refinement. Actual final aggregation
completed from locally generated ranked components; no remote writes.
