# Weighted heterogeneous and correlated-event multi-fault decoder

Research extension of APEDP `4f7598bc1e84c99bb39b6b0a6ef7c35f83f83967`.
The actual frozen three-round elementary extraction schedules (64 allocated
data + 63 dedicated ancillas = 127 physical qubits) and the existing noise
stress event builder are reused. Four profiles:

| Profile | CNOT | idle | prep | readout | adjacent idle pair |
|---|---:|---:|---:|---:|---:|
| uniform |1|1|1|1|0|
| gate/readout dominated |1|0.1|3|5|0|
| idle dominated |1|5|1|1|0|
| correlated idle pairs |1|0.1|3|5|0.2|

Multipliers times base rate p=1e-7 or 1e-5. Fault alphabets remain the actual
prior stress model: CNOT uniform nonidentity two-site Pauli, idle uniform
X/Y/Z, prep/read sign flip. Synthetic shock event acts on two adjacent
simultaneously idle data sites (equally weighted XX or ZZ). Shock event
locations themselves independent of each other and ordinary locations.
Two underlying events may overlap physical sites; their Pauli signatures XOR.
This models spatially correlated Pauli impacts, **not** calibrated device
crosstalk or arbitrary correlated event arrivals.

## Exact indexed MAP and conditional sampling

For an underlying event location i with independent probability p_i, odds
o_i=p_i/(1-p_i). Each outcome has exact normalized mass o_i divided by
the number of possible outcomes. Use common integer denominator D; index
single signatures A[s,t] by observed history and target. Accumulate B[s,t]
for all same-location ordered signature products with exact units; same
location outcomes cannot occur as two separate underlying events. Then
D2[s,t]=(sum A[a,x] A[s xor a,t xor x]-B[s,t])/2 gives exact distinct-location
pair mass in units D². Relative total ≤2 posterior mass is D² for the
zero-fault observation/target, D*A[s,t] for singles, D2[s,t] for pairs.
No O(L²) pair table. The choice is highest integer mass, smallest packed
target for ties; no fitting on sampled labels.

For each arm/profile/rate/task, draw 1,000 **held-out conditional exactly-two
underlying events** by sampling two independent integer odds-weighted event
locations, rejecting the entire pair if equal and redrawing both, and then
sampling uniform outcomes. This correctly weights unordered distinct pairs
by o_i o_j and includes shocks. The receipt includes exact expected pair-type
probabilities and sample draws by type. The same seed is used across rates
and tasks; results are not independent replications. The 64 independently
checked neighboring-shock XOR outcomes per circuit use the actual forward
Pauli simulator. Conditional two-event aggregate failure is a sample estimate,
not an exhaustive aggregate oracle. Per-request posterior is exact.

Compute P0=product(1-p_i), P1=P0 sum o_i, P2=P0 sum_{i<j} o_i o_j,
and exact P≥3=1-P0-P1-P2. Exact old ≤1 risk is independently reproduced from
the frozen stress receipt. New ≤1 decoder risk is replayed across every
single observation (conservative Cauchy bound can prove the winner unchanged
without pair lookups). Full-model MAP risk lower bound is exact old ≤1
MAP risk; upper bound is new exact ≤1 risk + total P≥2, no dependence on the
two-event sample. Estimated ≤2 risk uses exact new ≤1 contribution plus
P2 times sampled conditional failure; Wilson 95% interval measures only
conditional sample uncertainty. This is not a rigorous full unconditional
two-event proof. Omitted ≥3 probability separately reported.

## Observed-only, perfect terminal and noisy readout are separate

Observed-only: all three real noisy rounds, target complete terminal Pauli
coset (residual syndrome and logical characters). Perfect terminal: extra
ideal uncosted final syndrome, logical class target. No hidden final syndrome
in the observed mode. Optional destructive logical X/Z readout adds 64
independent noisy data measurement locations, only a single logical basis
outcome; not arbitrary encoded-state recovery.

## Conditional exactly-two observed-only sample (failures out of 1000)

| Profile | p | Cyclic old→new | Best incumbent new |
|---|---:|---:|---:|
| uniform |1e-7|876→177|245|
| uniform |1e-5|876→177|245|
| gate/readout dominated |1e-7|755→118|160|
| gate/readout dominated |1e-5|760→118|166|
| idle dominated |1e-7|852→168|205|
| idle dominated |1e-5|866→172|237|
| correlated idle pairs |1e-7|779→119|184|
| correlated idle pairs |1e-5|764→121|160|

The cyclic sample failure count drops in every profile and beats the best of
three incumbent schedules in all eight observed cells. Sample differences
should be interpreted with the Wilson intervals, not a universal advantage.
Higher underlying-event counts, arbitrary correlated time processes and
hardware remain open.

## Joint physical Pauli recovery on held-out extraction pairs

The optional joint observed-only arm uses actual prior PauliLift to construct
physical X/Z masks for the selected full-coset target. The lift verifies
commutation with every stabilizer and both logical representatives. Use one
Pauli gate for each nonzero site; a single stochastic XYZ recovery-gate fault
adds the corresponding physical coset label to the residual. For every
sampled extraction pair, independently integrate exact zero/one recovery-gate
fault probability at p_R=p and 5p. The empirical pair sample is not an
exhaustive extraction distribution. Histogram over actual correction gate
count gives exact empirical mean risk through one recovery fault and exact
empirical mean omitted probability for ≥2 recovery-gate faults. No hidden
perfect terminal syndrome, no assumption all those gates are faultless and
no routing hardware or quantum threshold claim. Remaining joint extraction
≥3 and recovery ≥2 decoding is not solved.

## Reproduce

From the repository geometry directory:

```bash
python qec64_weighted_multifault.py
python qec64_weighted_multifault.py --readout --output qec64-weighted-readout.json
python qec64_weighted_multifault.py --joint --output qec64-weighted-joint-recovery.json
python -m unittest -v test_qec64_weighted_multifault
```

All five tests pass: 100 independent random heterogeneous brute force
0/1/2 weighted posterior comparisons for every history, exact pair total
and tail, same-location exclusion with overlapping shock event, 20,000
weighted sampler draws, full tiny Poisson-binomial enumeration, and actual
physical PauliLift recovery probability on a toy sample. The four-arm runs
may be independently sharded with `--arm`; disjoint arm receipts combine
without changing results. Source and stress receipt SHA256 are pinned.

### Joint sample results at extraction p=1e-5, recovery gate p_R=5p

| Noise profile | Cyclic empirical risk interval from ≤1 recovery + tail | Best incumbent empirical lower | Cyclic mean correction gates |
|---|---:|---:|---:|
| uniform | [0.177288127,0.177288263] | 0.245076889 | 6.575 |
| gate/readout dominated | [0.118274986,0.118275117] | 0.166044141 | 6.122 |
| idle dominated | [0.172195478,0.172195551] | 0.237072810 | 4.422 |
| correlated idle pairs | [0.121280411,0.121280544] | 0.160063817 | 6.165 |

The cyclic empirical sample risk remains lower across these four profiles
with actual noisy correction masks; the incumbent masks are much cheaper
(approximately 0.98–2.00 gates on average across all incumbent profile arms;
cyclic max31). The reported interval is exact over the *fixed weighted
extraction samples*, accounting for unknown ≥2 recovery-gate events; it is
not an interval certifying true population failure. Sampling uncertainty
and full higher-order joint protocol remain open.

### Other task results and strict model bounds

All eight cyclic perfect-terminal, all eight noisy logical-Z readout, and all
eight noisy logical-X readout cells had 0/1,000 sampled failures with indexed
MAP. The interleaved and combined incumbent also had zero failures in all
these cells; ascending incumbent fails some perfect-terminal and Z readout
cells, and all X readout cells tie zero. This is not a universal proof or
a superiority result for these tasks. Noisy destructive logical X/Z readout
means measuring one logical basis bit; it cannot preserve arbitrary unknown
logical states.

At p=1e-7 all four observed-only profiles' cyclic rigorous full-model upper
bounds are below the strongest incumbent lower bounds. At p=1e-5 this remains
true for uniform, but the gate/readout dominated, idle dominated and correlated
pair profiles have overlapping rigorous bounds. Their conditional two-event
sample comparisons remain favorable, but do not close the rigorous
higher-rate gap. The samples and exact 0/1 risk contributions in the separate
joint receipt reproduce core observed-only result fields exactly.
