# Discovery → optimization: bounded T11/T12 with existing X7/Z4 certificate

Research work from APEDP `eabaf32a98c85c5f9e5e54e4965c31555ff3278a`.
Prior selected T10 mask8865237303809 exact any-logical interval
[3.288796908984208e-11, 3.302087791894977e-11]. Same 64 allocated data,
12 logicals, ideal independent physical X/Z components pX=.001,pZ=.0001.
X-basis spectator attachment via CNOTs from spectator to selected active
sites (19 X and33 Z checks), based on established CSS/BCH construction.
Circuit extraction, hardware threshold and arbitrary logical gates are
outside this certificate; prior noisy-circuit results are not transferred.

## Bounded exact Z geometry panel

Reuse frozen compressed parity-span scorer, with 679,121 exact physical Z
patterns of weight≤4 including spectator and full 12-bit logical classes.
For each candidate, additional syndrome bit parity(T & z_active) xor
z_spectator; verify compressed integer scores against complete panel and
independent selected dictionary oracle. Omitted Z≥5 probability exact
7.587117843705605e-14. No new weight5 Z certificate or decoder assumption.

Frozen seed10 file contains the 24 prior directly counted T10 finalists
first, then prior exact Z-ranked T10 masks, with duplicates removed to
2,048 seeds. Verified actual seed scores. Extend seeds by one site to
T11, add 100,000 seeded random T11 draws, and two local one-site swap
rounds around top256 exact Z-score candidates; canonicalize under verified
stabilizer-preserving cyclic/Frobenius automorphisms. Repeat T12 from best
2,048 scored T11. Exact unique orbit representatives: 334,985 T11 and
342,075 T12. T11 minimum Z units329823; T12 minimum329022. **Bounded
adaptive, not all T11/T12 subset orbits.**

## Safe partial X certificate pruning and full physical enumeration

Existing exhaustive original active X word list comprises all
6,619,455 nontrivial logical words of active wt13–21, with counts
1764,6300,7707,22932,177660,454020,352800,776160,4820112.
For an old active logical word L, spectator-X bit1 transforms it to
(L xor T)|(1<<63), physical weight wt(L)+|T|−2wt(L&T)+1;
spectator-X bit0 leaves active weight unchanged. With T11/T12 the
retained active wt≤21 list is **incomplete** for physical d≤14: missing
higher active words can contribute. Therefore use its partial logical-word
counts only as a **monotone lower bound on our upper-bound certificate**,
never as the exact X upper. All contributions to the minimumweight error
count union bound are nonnegative.

For each of top2,000 exact Z-ranked candidates per size, compute allowed X
certificate units to strictly beat prior lower, assuming exact Z upper +
fixed physical X tail≥8. Partial-word scan prunes once accumulated
nonnegative certificate contribution exceeds allowed units. This only rules
out the specified certificate, not true ML risk. 3,906 candidates had
positive allowed units (1,906 T11 and 2,000 T12), all received partial X scan.
3,877 monotone-pruned, 29 survivors (all T12). Direct physical split-table
enumeration of all 2^31−2^19 nontrivial logical X-centralizer words on
**all 29 survivors** counts every physical d≤14, replaces incomplete
partial counts, verifies full counts dominate partial counts and exact witness.

For actual ideal minimum-physical-weight X decoder through wt7, a failing
error e of wt w≤7 has an equally light or lighter chosen representative f
sharing syndrome, e xor f a nontrivial logical X word L. For d=wt(L)
and j=wt(e intersect L)≥ceil(d/2), number of possibilities is
C(d,j)C(64-d,w-j). Equal-weight partners (2j=d) counted once as unordered
pairs; each failing error maps injectively to a pair containing its fixed
selected representative. Sum coefficients times actual logical count A_d
for all d≤2w, multiply by exact likelihood pX^w(1-pX)^(64-w), add exact
Binomial(64,pX) omitted≥8 tail. This is the existing physical minweight≤7
certificate, a rigorous upper bound not exact X ML aggregate risk. No
higher-order decoder is presumed. Z certificate remains existing exact
truncated full-quotient ML through wt4 plus omitted≥5 tail. Independent
X/Z successes multiply; truncated Z alone lower-bounds combined risk.

## Marginal strict improvement

| Candidate | Exact lower | Certified upper |
|---|---:|---:|
| Prior T10 |3.288796908984208e-11|3.302087791894977e-11|
| **Selected T12** |**3.271640164072005e-11**|**3.285520965238441e-11**|

Selected mask **619317511169**, sites [0,10,14,16,17,20,21,25,28,29,36,39].
Z integer min mass329133 independently confirmed via complete Python
64-coordinate dictionary oracle, all 12 logical classes. Exact direct
physical X logical counts A2..A10 all zero, A11=13,A12=81,A13=2076,A14=7513.
Failure-count upper wt1..5 zero, wt6=43428, wt7=18787428. X upper
6.293683322937234e-14. The selected upper is below prior lower by
**0.0996091834%**: a rigorous but marginal improvement, not a dramatic
breakthrough against the already optimized predecessor. No strict T11
certificate from admitted top candidates; no claim that unsearched T11
or T12 geometries cannot win. All 29 partial survivors directly counted.
Retains substantially lower modeled block failure than older matched
4×noise-tailored [[15,3,5]] product-code lower1.670824108374555e-7, but
not a universal code-optimality or hardware claim.

Actual physical X minimum logical witness12108068353399095584 (wt11,
sites [5,8,15,23,29,34,47,51,59,61,63], syndrome0, logical char202).
Disjoint wt5 mask545292576 and wt6 mask12108068352853803008 share
syndrome384955720, logical chars1116 and1174 (XOR202), hence minimumweight
chooses wt5, not all wt6/7 correctable. Radius5 guaranteed. Z d≥7
unchanged conservative lower bound.

## Actual compact virtual validation

GTC MultiCSSSector head `bb2beb44f2a2a848d7f5254d490edab58229fd6b`,
engine SHA256 290839e4d4eca465d34890f7c56a362f4cff5d8a1b9a1c713243b5c612a755ad.
352/352 ideal bounded radius3 recovery cases on one arbitrary 4096-complex
logical amplitude state, zero measured infidelity, 512 independent affine
amplitude queries and an undetected logical control. This is compact
virtual checking, not the physical minweight≤7 decoder run or noisy
extraction. No dense physical state materialization. Root may separately
validate existing physical decoder on this code; no previous hardware or
circuit performance assumed.

## Reproduce

From repository geometry directory using GTC source on PYTHONPATH, NumPy,
g++ with OpenMP:

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 python qec64_parity_next1112.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_qec64_parity_next1112
```

Default CLI rebuilds exact compressed group panel, frozen seed10 adaptive
runs, original active-word list, partial count pruning and direct all
29 survivors. Optional `--reuse-artifacts` plus `--prior-artifacts`
verify final aggregation of separately executed exact local runs; seed,
all rank/count digests and complete 29 direct weights retained.
Four focused tests pass (5.564s): selected full dictionary oracle, general
wt1–7 reduced-universe brute pair coefficients, exact physical witness and
bound, bounded panel and compressed/full parity score. No remote writes,
default/production or prior result modifications.
