# Exact CNOT-shear search of the admitted cyclic 64-coordinate CSS code

Research-only comparison starting from APEDP
`aab065c2b8dfabc96e9dd1ca5919216f588310af` and actual GTC compact/native source
`fc92e33e0c4e0645009e5d03c9249d63c7413e76`. Both codes allocate 64 data
coordinates (63 active and fixed |0> spectator protected by Z check), encode
one logical qubit. Independent X and Z physical data-noise components
pX=.001 and pZ=.0001, ideal syndrome and ML; not a circuit-level noise model,
not hardware, no threshold or competition claim.

## Exact search

Conjugate every X stabilizer and logical X by CX(control,target): target
bit XOR control bit, and every Z stabilizer and logical Z by inverse
transpose: control bit XOR target bit. This preserves symplectic pairing,
independence and subgroup rank. Only active coordinates may be modified.
Original certified classical X distance≥15, Z distance≥8. Each CX changes
the weight of any binary mask by at most one, so one/two steps preserve
X distance≥14/13 and Z distance≥7/6. These are conservative lower bounds;
the search does not assert exact new distances.

The Z signature is 19 X check syndrome bits plus the logical-X character.
Only the target column changes under a CX. For each of 637,393 weight≤4
Z patterns, integer likelihood units are 9999^(4-weight); remaining common
probability factor is 9999^59 / 10000^63. Accumulate all signature masses,
and sum minimum mass of the two logical labels for each syndrome. C++
sparse per-site histogram updates exactly on changed-column patterns; integer
mass totals below 2^64. Undo every update and assert exact baseline score
restoration. This avoids re-enumerating every full pattern panel on each
candidate. No floating approximations in screening. Exhaust all 3,906 one-CX
moves; choose deterministic top four (many ties) and exhaust each of their
3,906 two-step neighborhoods. 15,624 second-CX paths, not all two-CX circuits.
Some two-step paths can coincide physically or cancel. Full deterministic
ranking SHA256 and top twenty retained for replay. Independent Python
dictionary oracle fully re-enumerates baseline and best one and two steps.
Any omitted Z weight≥5 contributes at most its exact probability, and X
distance guarantees a decoder correcting up to floor((dX-1)/2) errors.
With independent X/Z components, combined upper is Zupper + Xtail -
Zupper*Xtail. Lower is truncated Z ML risk alone. The fixed spectator may
be recovered perfectly under ideal measurement.

| Candidate | Exact Z min mass units | Total failure interval |
|---|---:|---|
| Prior cyclic |101808|[1.0120907143e-11,1.0194544795e-11]|
| Best one CX (0→3) |95156|[9.4596204630e-12,1.0056382530e-11]|
| Best two CX (0→3 then 22→20) |89465|[8.8938684342e-12,9.4906305010e-12]|

The one-step lower than baseline upper does not suffice as evidence, but its
**upper** is also below the prior lower. The two-step candidate's upper is
6.227% below the prior *lower* (2.65x below the earlier unequal-block incumbent
2.51678125264e-11). This is a genuine bounded model improvement, not a local
code equivalence assertion: the physical iid channel is not preserved by
nonlocal CNOT conjugation. There were 1,512 tied best one-CX candidates and
four tied best two-CX paths within the beam. A stronger concurrently discovered
root-family CSS code has subsequently been reported with total upper
5.967620668115825e-13. Therefore retain this as a separately reproducible
positive improvement over the previous cyclic baseline, **not** the new
overall research winner.

## Actual virtual code verification

Instantiate real GTC CSSCode/CSSCodeSector on the transformed masks. All
1,048,576 basis-branch words (524288 each) verify exact CNOT-permuted support
from the actual original code, no dense 2^64 vector. Independent inverse
coordinate compact amplitude/syndrome comparison for 512 injected error
cases (2,048 amplitude queries). Actual bounded radius-three CSS decoder:
192/192 single Pauli, 80/80 weight-two and 80/80 sampled weight-three errors
corrected on one arbitrary non-Clifford logical state; weight-four 55/80
correct, 25 abstentions; weight-eight 80 abstentions. No incorrect admitted
sample, not proof universal correction beyond certified radius.
128 abstract logical steps. Undetected logical negative control changes state
with zero syndrome. Abstract encoded logical gates and ideal syndrome
correction only, no noisy gate gadget or hardware inference.

Use unchanged GTC native C engine source compiled locally with an explicit
new candidate geometry header; no overwrite of official fixed-geometry
native artifact. 4,865 candidate native/compact command comparisons,
max complex difference 3.83e-15, exact syndrome/frame/correction agreement.
Additionally verify committed native binary SHA256 against manifest and query
the *original* code in inverse CNOT coordinates (704 commands, zero complex
difference); this is an independent equivalence check, not a claim that the
committed executable directly supports arbitrary new geometries. The local
candidate header and executable hashes are documented; actual committed
native geometry remains intact.

## Reproduce

From the repository geometry directory using GTC checkout at the pinned head,
g++ and cc available:

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_qec64_shear_search
OPENBLAS_NUM_THREADS=1 python qec64_shear_search.py --gtc /path/to/axiom-gtc
```

Four focused independent tests pass, including exact oracle, rank/commutation,
symplectic inverse and column update. Actual full CLI executed and produced
receipt. Research scripts, no default/candidate submission or stage changes.
