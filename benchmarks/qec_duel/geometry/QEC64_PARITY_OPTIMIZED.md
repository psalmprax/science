# Discovery → optimization: spectator parity extension of high-rate CSS

Research-only work from APEDP
`b583f2f185be2263a0e0551b43d1a02588eeceb3`. Previous 64 allocated data/12
logical cyclic code (63 active + fixed spectator) has ideal iid biased
code-capacity any-logical failure interval [4.325810992362939e-11,
4.385487199041818e-11] at pX=.001, pZ=.0001. All comparisons retain exactly 64
data and k12, independent X/Z components, ideal perfect syndrome. These
are analytic code-capacity bounds, not hardware extraction threshold,
circuit-depth/resource improvements or a novel foundational BCH claim.

## Negative broader union search

Exhaust all 784 cyclic binary coset-union representatives (modulo unit
coordinate permutations) with certified X BCH bound≥13, Z bound≥3 and
k≥12; 246 have k12. Exact truncated full k-bit Z quotient risk through
weight3 safely rejects 780 families whose lower already exceeds previous
k12 lower (not a general Pareto rejection at higher rate). Four survivors
evaluated through all 637,393 weight≤4 patterns. Best k12 is unchanged
prior root pair (126,14), 435141 integer risk units. No strict win in this
admitted panel. Not all CSS codes, not all root sets with other distance
certificates, nor all extensions of higher-rate codes. Established BCH
construction, see [On Quantum and Classical BCH Codes](https://arxiv.org/abs/quant-ph/0604102)
and [Asymmetric Quantum LDPC Codes](https://arxiv.org/abs/0804.4316).

## X-basis spectator optimization

Transform fixed spectator |0> to |+> and apply CNOT(spectator→q) for each
active coordinate q in subset T. Active X stabilizers and logical X masks
unchanged; add X stabilizer (1<<63)|T. Existing active Z checks and
logical Z representatives add spectator bit iff odd intersection with T.
Old spectator Z check removed. Stabilizer rank 52, X checks19/Z checks33,
paired logicals k12. This is equivalent to an ideal encoding Clifford on
the old code, but **not** to relabeling iid data noise: the transformed
physical noise has different effective structure.

Z errors get one extra syndrome bit, parity(T & z_active) xor z_spectator.
All 679,121 patterns are exactly enumerated by the script (see receipt
for exact count); risk includes spectator Z errors. More precisely
sum_{w=0..4} C(64,w) = 679,121, with integer weights 9999^(4-w), common
factor 9999^60 / 10000^64. Aggregate probability within each full k-bit
logical class and X-check syndrome including the new parity, then maximum
mass per syndrome gives exact truncated Z ML risk. Precompute sorted
prior syndrome/logical classes; each attachment splits the mass for every
class into the new syndrome bit without resorting. Independent full Python
dictionary oracle checks the selected transformed masks directly.
Omitted Z weight≥5 probability exact 7.587117843705605e-14.

One/two-site subsets initially screened explicitly, with rigorous X
effective channel mixture: spectator X flip toggles all T bits in the
original active X error, so conditional active Bernoulli rates on T are pX
or 1-pX; outside T unchanged. Use old dX≥13 for radius6. One-site is a
strict win, two-site raw mixture upper is not. Then improve X proof using
exact physical low-weight logical incidences and search larger subsets.

## Exact physical X proof, no transfer of old radius

Exhaustive Gray-code traversal of all 2^30 original active X-centralizer
words (18 X stabilizer +12 logical rows) yields exactly 1,764/6,300/7,707
nontrivial X logical words of weights13/14/15, zero stabilizers of these
weights. Count actual pair/triple/quadruple support incidences by colex
index. Validate marginal sums for all six incidence arrays. For spectator
X bit1, a prior active X logical word L becomes mask (L xor T)|(1<<63)
with physical weight wt(L)+|T|−2|L intersect T|+1. For bit0 weight unchanged.
Hence for |T|≤4 counts A10,A11,A12 of transformed nontrivial logical
words computed exactly from these incidences. No other original words can
contribute to physical weight≤12 (old dX≥13). Specifically |T|4:
A10 = Q13, A11 = Q14, A12 = sum over 4 triple incidences T13 −4Q13+Q15.
The selected code's exact A10=0,A11=9,A12=58 verified by a second, independent
split-table exhaustive traversal of 2^31−2^19 nontrivial physical
X-centralizer words on the transformed masks. All physical X logical
weights≤10 absent, so actual dX=11 and physical radius5 guaranteed.
Z nontrivial logical distance remains ≥7 (active component must already
be old nontrivial logical Z), not claimed equal.

For ideal minimum-weight physical X syndrome decoding, if a weight-w
error e fails, fixed selected representative f of same syndrome differs by
nontrivial logical X and has weight≤w. For w≤4 this is impossible because
minimum dX≥10 in admitted |T|≤4 examples. At weight5, only disjoint equal
weight5 errors differing by weight10 word: at most A10*C(10,5)/2.
At weight6, weight10 difference allows |e intersect L|=5 (equal weight6
partner, outside one of 54 sites, divide by2) or 6 (weight4 partner).
Weight11 allows disjoint 6/5 pair, weight12 disjoint 6/6 pair. Thus upper
count is A10*(C(10,5)*54/2+C(10,6))+(A11+A12)*462. Equal-weight
unordered-pair bound is valid because each failing event maps injectively
to its fixed selected representative, no pair double counts two failures.
For selected T4, wt5 failure upper0, wt6 failure count upper30954;
X failure upper6.202004945277936e-13 = exact weighted wt6 count + exact
Binomial(64,pX) omitted ≥7 tail. This is a conservative union bound,
not exact X ML failure. Keep the smaller of this and effective-mixture
bounds when available.

Independent direct witness: physical X mask 9944247202237120516 (wt11,
logical characteristic178, syndrome0). Disjoint error masks 20401356804
(wt5) and 9944247181835763712 (wt6) share syndrome2909136036 but logical
labels1653 and1735 (XOR178). Thus wt6 is not universally correctable;
minimum-weight chooses wt5 in this pair. No false transfer of old radius6.

## Exact attachment search results

Verify coordinate rotations and Frobenius q→2q mod63 preserve both
actual active stabilizer row spaces, with spectator fixed. These permutations
preserve iid noise and logical block failure (logical labels may relabel).
Enumerate canonical representatives of all size1–4 active attachment
subsets under these verified automorphisms; no size≥5 claim.

| Attachment | Orbits / all subsets | Selected active sites | Exact certified failure interval |
|---|---:|---|---|
| Prior fixed spectator | – | – | [4.3258109924e-11,4.3854871991e-11] |
| T1 |1 /63|0|[4.0247874691e-11,4.0908567051e-11]|
| T2 |7 /1953|0,1|[3.8118688851e-11,3.8815196478e-11]|
| T3 |114 /39711|0,1,7|[3.6583329164e-11,3.7279836791e-11]|
| **T4** |1607 /595665|0,1,10,12|**[3.5461779032e-11,3.6157850705e-11]**|

Every selected upper is below its preceding lower, not merely a tightened
upper. Final selected T4 upper is 16.4137% below the original lower,
same data budget and full k12 block risk. Stronger original matched
4×noise-tailored [[15,3,5]] product-code lower1.670824108374555e-7,
so selected bound remains substantially lower (≈4621×). Not a comparison
against all known codes, not noisy extraction or physical threshold.
Previous product code exact reference from APEDP high-rate receipt.

## Actual compact virtual validation

Actual GTC MultiCSSSector at head
`8769f2b37d43eea49a7d2056af04ef9237ba98c1`, engine SHA256
290839e4d4eca465d34890f7c56a362f4cff5d8a1b9a1c713243b5c612a755ad.
Construct real transformed MultiCSSCode (64 data, 12 logicals, 4096 complex
amplitudes), validate 192 single Pauli errors +80 random doubles +80 triples
on one arbitrary phase-bearing logical state with bounded radius3 decoder;
352/352 ideal recovery, zero measured infidelity; 512 independent affine
amplitude queries, undetectable logical control. Each encoded basis branch
support524288; full arbitrary logical superposition would have 2^31 physical
support words and is not materialized. Ideal measurement and abstract
compact state, not actual fault-tolerant logical gadget or hardware.

## Reproduce

From repository geometry directory using GTC source on PYTHONPATH, NumPy,
g++ and cc, no remote writes:

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python qec64_union_search.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python qec64_parity_extension.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python qec64_parity_optimized.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_qec64_parity_optimized
```

Source matrices and exact fractions in JSON. No default, candidate submission
or stage changes. Physical noisy extraction, heterogeneous/correlated actual
gate channels, physical recovery cost and higher-order circuit decoder
need independent evaluation for this new high-rate geometry; prior cyclic
single-logical or high-rate circuits cannot be inherited.
