# Indexed distinct-location 0/1/2-fault MAP decoding

Research-only extension of APEDP `f80aa3149783b24f35122d35ecf992c0626b7b75`.
All four three-round noisy extraction schedules are regenerated from
`qec64-noisy-extraction-final.json`, with SHA256 schedule replay, same 64
allocated data +63 ancillas (127 allocated physical qubits), independently
uniform stochastic Pauli fault channel including prep/readout and idles.
Observed-only uses all three noisy rounds and targets final data coset
(terminal syndrome and logical characters). Perfect-terminal supplies an
extra ideal, uncosted final syndrome and targets only logical class. Neither
task is hardware verification or a fault-tolerance threshold.

## Exact per-observation posterior without storing all pairs

For each location i, each of its 1, 3 or 15 possible nonidentity fault outcomes
has integer weight 15/alphabet_size. Pack the backwards-propagated observed
history as low bits, target coset as upper bits. Index single signatures by
observed bits with integer target counts A[s,t]. Independently accumulate
all same-location **ordered** products B[s,t] under signature XOR, including
identical outcomes. For requested observation s, compute

```
D[s,t] = (sum_{a,x} A[a,x] * A[s xor a,t xor x] - B[s,t]) / 2.
```

This is exact unordered distinct-location pair mass in units 1/225; subtract
same-location products because the noise model allows one event per location.
No O(L²) pair table. The indexed lookup time is proportional to the number
of distinct single observations times the target-group products; index size
is linear in locations because each fault alphabet has at most 15 outcomes.
At p=u/v, all ≤2 masses share a factor
(1-p)^(L-2)/(225 v²). The exact relative integer mass is
225(v-u)² for no fault (only observation/target 0),
15u(v-u) A[s,t] for one fault, and u²D[s,t] for two. MAP picks the largest
mass, with smallest packed target breaking ties. Decoder can evaluate any
requested history, including unseen histories, and is not trained on sampled
test labels. Histories impossible under ≤2 faults default to target 0;
higher-order decoder is not implemented.

Exhaustive zero/single-history replay compares old and new exact failure
contributions. For acceleration, if a unique single winner's relative gap
exceeds the upper bound on competing pair mass for all three p values,
the winner is unchanged. For nonzero s, twice the pair mass is bounded by
2 A0 As + sum_{a≠0} Aa² (integer aggregate observation masses; Cauchy-Schwarz
on shifted nonzero vector, before same-location subtraction). This conservative
bound skips only decisions proven unchanged. Full no-skip replay and bound-
accelerated replay produced identical results for all 24 arm/task/rate
combinations. All ≤1 failure units stayed unchanged; exact prior risk
bounds therefore remain valid.

## Held-out exactly-two-location conditional evaluation

2,000 pairs drawn uniformly from distinct locations per circuit using seed
261229, one independently uniform fault outcome at each selected location.
The same samples are evaluated in both decoding tasks and at all three tested
p values (1e-8, 1e-7, 1e-5). Each circuit's first 128 pairs additionally
checked through the independent forward Pauli circuit (512 checks).
Exact per-observation posteriors, **sampling only for aggregate two-event
risk**, not an exhaustive enumeration of all possible two-event histories.

| Three-round arm | Observed-only old → indexed MAP failures | Perfect-terminal old → indexed MAP failures |
|---|---:|---:|
| Cyclic combined |1761 → 325|771 → 0|
| Incumbent ascending |1886 → 459|537 → 35|
| Incumbent interleaved |1873 → 479|504 → 0|
| Incumbent combined |1422 → 563|293 → 0|

Counts identical across the three p values (not independent repeated
experiments). Cyclic combined observed conditional failure 16.25% vs 88.05%
previously, 81.5% fewer sampled failures. The best observed incumbent
ascending has 22.95% conditional failure. The cyclic sample also contains
zero perfect-terminal failures, but so do the two optimized incumbent
samples; zero out of 2,000 does not certify universal two-fault correction.
Wilson 95% sample intervals and paired fixed/regressed counts are in receipt.
All held-out observations had exact support under the indexed model, unlike
the prior <=1 lookup. Cyclic observed index 13,372 distinct observations,
14,762 single target cells, 14,762 same-location correction cells. No full
pair table.

For each tested p, P0 and P1 contributions are exact, P2=binomial(L,2) p²
(1-p)^(L-2) is exact, P≥3=1-P0-P1-P2 exact. Receipt estimates truncated
full-risk contribution by exact ≤1 plus P2 times conditional sample failure,
with Wilson sampling interval. This is **not** a rigorous unconditional
2-fault failure interval. Separately, rigorous full-model optimal MAP risk
has lower bound old exact ≤1 MAP risk, upper bound new decoder's exact ≤1
risk + total P≥2 (discarding all two/higher performance). At p=1e-5, even
this conservative proof gives cyclic combined observed upper
0.004883561413047276 below ascending incumbent lower 0.00637366934474087
(at least 23.38% lower under this stipulated channel). This is an exact
inequality based on the total tail, not on the conditional sample.
Cyclic observed estimated truncated risk at this p is 0.004026624;
exact omitted ≥3 mass 1.55323415e-5. Broader real noise and high-rate
tests, scalable ≥3 exact or approximate decoders, and hardware validation
remain open. No perfect-terminal overall superiority proven on samples.

## Reproduce

```bash
python qec64_multifault.py
python -m unittest -v test_qec64_multifault
```

Four focused tests pass: 160 independent small random cases fully enumerate
all unordered distinct-location outcomes, compare every observed history
and exact relative p-weighted mass, explicit same-location exclusion and
zero history, exact high-order probability tail, and frozen circuit forward
replay. Existing defaults, candidate submissions and stage remain unchanged.
