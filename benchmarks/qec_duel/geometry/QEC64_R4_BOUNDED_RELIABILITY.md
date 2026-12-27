# R4 independent 64-data/12-logical QEC reliability follow-up

Separate research branch after the frozen virtual-simulator R4 checkpoint.
The existing T12 mask 619317511169 remains incumbent; its certified any-logical
failure interval is [3.271640164072005e-11, 3.285520965238441e-11] under the
same independent iid physical component channel pX=1/1000, pZ=1/10000,
ideal syndrome, 64 physical data and 12 logical qubits. Capacity, channel,
decoder certificate, source inputs and original benchmark are unchanged.
No comparison to 1-logical-qubit codes, physical noisy extraction or hardware.

## Two adaptive finite panels

1. Evaluate all specified one-site add/delete/swap neighbors of six lowest
   prior exact bound finalists, plus two additions to incumbent: 5,331
   distinct physical masks (T11–T14).
2. Around the lowest Z-score masks at sizes 12,13,14 from panel 1, all
   add/delete/swap neighbors plus two additions to T13/T14: 4,541 distinct
   masks (T11–T16).

These are 9,872 evaluations across panels; overlaps may occur. The exact
compressed Z4 scorer is the existing 679,121-error complete physical
weight≤4 quotient scorer, compared independently against the complete panel
on the admitted best/worst controls. The minimum Z score fell from incumbent
329133 integer units to 328326 in panel 1 and 327852 in panel 2. Selecting
on Z alone is incorrect: larger attachments can reduce X distance.

A candidate can strictly improve the incumbent via the existing rigorous
certificate only if its Z-upper combined with the unavoidable X-tail
term of this certificate is below the incumbent lower. 5,330 masks in
first panel and 4,534 in second were thus excluded **for that certificate**,
not proved worse in actual optimal-decoder risk. The first panel retained
one candidate; the next retained seven, of which one was already evaluated,
five were selected under fixed quota, and one deferred. The quota was four
per size, maximum 16 new exact X enumerations; this leaves untested candidates.

Each of the six new retained physical candidates received direct split-table
enumeration of all 2^31−2^19 = 2,146,959,360 nontrivial logical X-centralizer
words, exact counts through physical distance 14, and a checked minimum
weight logical witness. Combined X7/Z4 upper bounds use the audited exact
pair coefficient formula. Every retained candidate's upper bound worsened.
Panel 1 best mask 576461371620934721 had X d=9 (incumbent d=11); panel 2
minimum X distances varied 7–9. No certificate improved the incumbent.

## Stronger independent falsification, not just upper-bound rejection

For every directly evaluated mask, independently enumerate all nontrivial
logical X masks of weight≤10 and validate syndrome-zero/nonzero-logical
characters. For each low-weight mask L, enumerate all partitions e,f with
e xor f=L and both weights≤5. Deduplicate physical error masks across all
partitions and all L. Group by complete physical X-error syndrome and complete
12-bit logical character. For each syndrome the restricted error mass minus
the largest logical-class mass is a rigorous lower bound on even optimal
decoder failure, since including extra error patterns cannot reduce the
sum-minus-max functional.

The exact integer mass for each retained weight w≤5 is 999^(5−w) with
common factor 999^59/1000^64. Combine this X lower with the complete Z4
lower as x+z−xz under the pinned independent CSS component model.
This lower does not assume the minimumweight decoder for all higher-weight
responses. It is not a bound for unmodeled coherent/circuit noise.

| Source | Candidate mask | Combined rigorous lower | Incumbent rigorous upper |
|---|---:|---:|---:|
| panel 1 |576461371620934721|3.3467627241167476e-11|3.285520965238441e-11|
| panel 2 |576461375932679233|3.35783532446571e-11|3.285520965238441e-11|
| panel 2 |576461371621196865|9.885374146577348e-11|3.285520965238441e-11|
| panel 2 |576461371621197377|9.886109719650012e-11|3.285520965238441e-11|
| panel 2 |576461375916164161|9.8836651985486e-11|3.285520965238441e-11|
| panel 2 |576461371637974081|9.884718857274309e-11|3.285520965238441e-11|

All six candidate lower intervals are strictly above incumbent upper.
This falsifies these six candidates even with an optimal ideal decoder.
It does not prove global optimality over all spectator masks or other
families. The first candidate has two weight9 and five weight10 logical
words, 1,764 distinct physical error masks, 882 ambiguous syndromes, and
X failure lower 8.314428261069413e-13. Its narrower Z score is insufficient.

## Reproduce

From this directory, GTC on PYTHONPATH, NumPy, g++ OpenMP:
```sh
export PYTHONPATH=/path/to/axiom-gtc/src
export OPENBLAS_NUM_THREADS=1
python qec64_r4_local_search.py --output /tmp/qec64-r4-local-search.json
python qec64_r4_witness_lower.py /tmp/qec64-r4-local-search.json --output /tmp/qec64-r4-witness-lower.json
python qec64_r4_adaptive_followup.py /tmp/qec64-r4-local-search.json --output /tmp/qec64-r4-adaptive-local.json
python qec64_r4_all_witnesses.py /tmp/qec64-r4-adaptive-local.json --output /tmp/qec64-r4-adaptive-witnesses.json
python -m unittest -v test_qec64_r4_local test_qec64_parity_next1112
```

Four frozen receipts contain source SHA256, exact rational comparisons,
full masks, witness counts/classes and deterministic ranking digests. Both
bounded rank/search replays completed in about 14 seconds each locally.
Three new receipt/independent exact lower-mass tests and four existing
incumbent tests passed. No remote writes or incumbent replacement.
