# Higher-rate cyclic CSS discovery for 64 allocated data coordinates

Research-only extension from exact APEDP draft
`c2859609db5596bbd2c5037c6385560a8172f414`. Same 63 active coordinates and one
fixed spectator as previous single-logical cyclic experiments; 64 allocated
data qubits. Independent per-site X/Z physical components pX=.001, pZ=.0001
(Y from both independent components), ideal syndrome and ML. Report **any
logical failure among all k encoded qubits**, not average logical error.
No transfer of previous single-logical code guarantees to a higher-rate code.
No circuit-level failure threshold, physical ancilla accounting, hardware,
or general quantum speedup claim.

## Established construction and exact search

CSS codes constructed from classical BCH codes and asymmetric distances are
established research, not a new coding-theory construction: see Sarvepalli,
Roetteler and Klappenecker, [Asymmetric Quantum LDPC Codes](https://arxiv.org/abs/0804.4316),
and Aly, Klappenecker and Sarvepalli, [On Quantum and Classical BCH Codes](https://arxiv.org/abs/quant-ph/0604102).
This work selects and independently scores candidate instances under the
specified channel; it does not assert novelty of the roots or an optimal
quantum code across other constructions.

Use existing GF(64) consecutive-root generator and Horner verification.
Enumerate all distinct root-set intervals whose closure has consecutive
length≥8 for X and ≥4 for Z; require dual containment / CSS commutation,
k≥8, and reduce coordinate-reversal-equivalent pairs. Screen 164 compatible
families, k8–27, with exact full k-bit logical quotient labels. Construct
independent CSS X/Z stabilizers, extend each classical space to a logical
basis, use GF(2) inversion of the pairings to obtain paired representatives
X_i,Z_i with delta commutation, and check ranks and all required commutations.
Classical BCH distance lower bound is the consecutive-root length+1,
therefore bounds the relevant logical distance; may not equal actual distance.
Spectator Z check added and fixed physical spectator corrected ideally.

For each family enumerate all 637,393 weight≤4 Z errors. Group by actual
X-check syndrome **and all k logical characters**, aggregate integer
probability weights 9999^(4-weight), then choose the maximum-probability
logical class for each syndrome. Sum total-minus-max integer risk.
Common factor 9999^59 / 10000^63 yields exact lower bound on Z ML failure.
Independent full Python dictionary oracle checks selected k9/k12 and every
frontier candidate. Add exact omitted Z weight≥5 tail for upper bound.
Independent X distance cert guarantees correction through floor((dX-1)/2);
exact binomial X tail is a conservative upper bound. Because X and Z physical
components independent and CSS decoding decouples, total upper is
Xtail + Zupper - Xtail*Zupper, and total lower can be the Z lower.

## Same-budget multi-logical comparisons

| Code | Allocated data | k | dX lower | dZ lower | Any-logical failure |
|---|---:|---:|---:|---:|---:|
| 9 independent Steane [[7,1,3]] + spectator |64|9|3|3|1.8999292126735704e-4 exact|
| Selected cyclic k9, X roots[1,10], Z[8,5] |64|9|11|6|[2.5051750354e-13,6.5026385397e-11]|
| 4 independent prior noise-tailored [[15,3,5]] + 4 spectators |64|12|5|5|lower 1.670824108374555e-7|
| Selected cyclic k12, X roots[1,12], Z[1,6] |64|12|13|7|[4.3258109924e-11,4.3854871991e-11]|

The nine-Steane exact ML baseline enumerates all 2^7 bit-component patterns
with Hamming syndrome and all-ones logical parity; product-block success
computed exactly. The stronger k12 reference uses existing APEDP
`higher-order-independent.json` exact prior noise-tailored distance-five
stabilizer bound, raised to four independent blocks by 1-(1-risk)^4.
Thus selected k12 upper is **3809.89× below** the matched prior k12 reference
lower at the stipulated biased ideal data channel. Selected k9 upper is
2.9218 million times below the complete exact Steane product risk. These
are improvements against the specified product-block references, not claims
against every known 64-qubit high-rate code or physical extraction circuit.
The selected k12 code uses 5.333 allocated data/encoded logical vs 64 for the
previous one-logical candidate, but it does not preserve that code's
single-logical error bound.

## Rate/error frontier within this bounded search

| k | allocated data/logical | certified block failure upper |
|---:|---:|---:|
|11|5.82|3.99072e-11|
|12|5.33|4.38549e-11|
|13|4.92|6.54273e-11|
|17|3.76|1.04087e-10|
|18|3.56|1.08034e-10|
|19|3.37|4.49833e-9|
|20|3.20|6.73667e-9|
|21|3.05|6.74062e-9|
|22|2.91|1.11310e-8|
|24|2.67|2.38032e-8|
|26|2.46|4.22220e-8|
|27|2.37|4.41635e-8|

These are non-dominated certified upper-bound points in the admitted panel
(higher k, lower upper risk). No direct matched competitor is claimed for
k>12. Full 12-logical arbitrary encoded state may require 2^(18+12)=2^30
physical support words, outside the existing 1,000,000 sparse cap. The
generic compact multi-logical simulator can represent a numerical
4096-component logical state with exact binary checks and frames; this
does not make the entire 64-physical-qubit Hilbert space tractable or show
physical quantum speedup.

## Reproduce

From repository geometry directory:

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python qec64_highrate.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_qec64_highrate
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python qec64_highrate_sparse.py
```

Four focused tests pass: exact family count, all independent stabilizer and
logical pairings, independent exact full-quotient oracle and integer mass
agreement, exact reference ratios and Pareto domination. Source branch,
stabilizer masks, exact fractions, and all 164 rows retained. No stage,
default or competition submission changes.

### Actual sparse physical encoder validation

Pinned GTC sparse source head `d467f438aa562beb48e2ee146064e439bff92bea`,
engine SHA256 `5fc0dafc630c330245b0b6aca4d42301dad4a2481798eb716a645d81ad62f0b7`.
RREF stabilizer rows define a physical H/CNOT encoder from |0>^64.
The actual existing SparseQuantum engine executes 368 gates to generate
all 262,144 words of the encoded |0>^12 basis branch, then a separate 388-gate
encoder generates an encoded logical Bell pair (logical labels 0 and 3;
remaining ten qubits fixed) with 524,288 exact support words. All 786,432
basis/Bell words independently checked against generated affine support
and every required Z-check parity. Physically apply logical Z0 and X0
operators, verify exact Bell sign and branch permutation, restore them.
Every weight≤3 bit-component pattern per axis (43,745 including spectator)
checked for syndrome/logical-class consistency, with 320 algebraic single
and double Pauli recoveries and two actual physical Bell state recovery
experiments. An undetected logical phase changes the Bell state as expected.
Entire physical Bell trajectory 471 gates. No physical native multi-logical
hardware or dense 2^30 arbitrary support claimed. This actual encoder does
not simulate noisy syndrome extraction or a fault-tolerant logical gadget.
