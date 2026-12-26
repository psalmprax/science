# Discovery → optimization: T9/T10 attachments and physical X weight-7 certificate

Research work from APEDP `b4b99799807ca950e9ec8c6dc0346f1228f1fecb`.
Prior selected T8 code 64 data/12 logical block interval
[3.325386699263363e-11, 3.3956913923568654e-11] for independent physical
X/Z components pX=.001 and pZ=.0001, ideal syndrome and code-capacity.
Use same allocated 64 data, 12 logicals, 19 X and 33 Z checks. X-basis
spectator extension of established cyclic CSS/BCH code via CNOTs from
spectator to attachment subset. No novelty of fundamental construction,
hardware threshold, physical noisy extraction or universal optimality claim.

## Bounded exact Z geometry search

Reuse prior compressed exact full quotient Z integer scorer (679,121
physical weight≤4 patterns including spectator, all 12 logical bits).
All-weight4 ambiguous syndrome groups collapse to exact parity-difference
span checks; dominant weight3 groups constant; 274617 fixed units and
66,213 compressed span groups. Verify actual cyclic/Frobenius automorphisms
of the base check spaces and canonicalize masks under them. Verify
compressed scores against full exact sorted quotient panel and independent
selected dictionary oracle. No sampled scoring for the admitted candidates.

Start from 22 retained promising T8 masks, including prior winner, earlier
Z-only leaders and joint certificate leaders. For T9, extend each by one
site, add 100,000 deterministic seeded random subsets, then two rounds of
one-site swaps around top 256 exact Z-score candidates. For T10 extend
top 2,048 scored T9 masks, add 100,000 seeded random subsets, two analogous
swap rounds. Exact scored distinct orbits: **297,383 T9**, **316,286 T10**.
This is explicitly bounded adaptive search, not exhaustive T9/T10 orbit
enumeration.

T9 minimum Z units332183; T10 minimum330790. The previous X certificate
through weight6 (omitted≥7) would not necessarily permit a strict win,
so tighten the new candidate certificate through physical weight7.

## Physical X low-word screen and exact direct finalists

Exhaust all 2^30 original active X-centralizer words with actual logical
label. Nontrivial logical active weights13..21 counts:
1764,6300,7707,22932,177660,454020,352800,776160,4820112
(total6,619,455). No lower weights observed, consistent with prior BCH
distance≥13. When spectator X bit1, a prior active X word L becomes
(L xor T)|(1<<63), physical weight wt(L)+|T|−2wt(L&T)+1.
Without spectator-X bit, active original weight unchanged. Any physical
logical X word wt≤12 for admitted |T|≤10 thus derives from old active
wt≤21. Exact transformed counts through physical wt12 are available
from retained active word list, not a heuristic distance estimate.

For each size screen **top 1,000 exact Z-ranked** candidates by partial
X certificate through weight6 plus full omitted≥8 tail (temporarily omit
nonnegative weight7 failure contribution). For given Z upper and target
prior lower, compute maximum allowable X certificate contribution in
integer units 999^58/1000^64. As logical low-weight terms are accumulated,
stop if monotone partial sum exceeds this exact integer threshold. This
safely rules out strict improvement under this certificate, not actual ML
risk. Out of 2,000 candidates, 1,823 monotone-pruned, 177 survivors (T9
30, T10 147). Rank survivors by partial certificate, directly enumerate
physical low logical words through weight14 for **24 finalists of each
size**, 48 total. No claim global best even across uncounted survivors.

Physical direct enumeration splits all 31 independent physical X rows
(19 stabilizer+12 logical) into 2^15 and 2^16 tables, XORs every pair
except trivial logical sector, independently counts every physical
nontrivial X logical word weight≤14. For each of 48 finalists, verifies
direct weights≤12 equal prior active-word incidence screen and confirms
exact partial probability units.

## Exact wt7 minimum-weight failure union bound

Fix a deterministic minimum-physical-weight representative f for each
observed syndrome among available errors of weight≤7. Any failing error
e of weight w≤7 has logical difference e xor f of weight d≤2w and
nontrivial logical character. For j=|e∩L|≥ceil(d/2), number of candidates
for fixed logical word L is C(d,j)C(64-d,w-j). When 2j=d, wt(f)=wt(e), so
count each unordered pair once: mapping each failing error to its fixed
chosen representative is injective into these unordered pairs. If wt(f)<w
no divide. Multiply by actual A_d logical words of each weight d, then
sum over d and j to get conservative failure-count upper for weight w.
Exact binomial likelihood weighting pX^w(1-pX)^(64-w), plus exact
Binomial(64,pX) omitted ≥8 tail. This is a true upper bound on the risk
of the stipulated minimumweight decoder (and therefore ideal ML), not
exact X aggregate failure. Direct enumeration below certifies selected
dX=11; all weight≤5 correctable, not all weight6/7. Z bound unchanged:
exact truncated full-k-bit ML through weight4, add omitted Z≥5 mass.
Independent X and Z physical components give combined risk upper using
product success; truncated Z alone gives total lower.

## Definitive selected result

| Candidate | Exact lower | Certified upper |
|---|---:|---:|
| Prior T8 |3.325386699263363e-11|3.3956913923568654e-11|
| Best admitted T9 |3.302892079485659e-11|3.3166357108022683e-11|
| **Best admitted T10** |**3.288796908984208e-11**|**3.302087791894977e-11**|

Selected mask **8865237303809**, sites [0,9,17,20,22,24,27,28,36,43].
Z exact min mass330859 integer units independently confirmed through full
64-pattern Python dictionary oracle, Z omitted probability
7.587117843705605e-14. Direct physical X counts: all logical weights≤10
zero; A11=16,A12=65,A13=2081,A14=7553. Failure-count upper weights2..5
zero, wt6=37422, wt7=18,542,040; exact X upper5.70376506725144e-14.
T9 upper strictly below prior lower; T10 upper also below T9 lower.
T10 upper ~0.7006% below prior lower, and ≈5060× below earlier matched
4×noise-tailored [[15,3,5]] product-code lower1.670824108374555e-7.
These strict intervals compare the actual new geometries in the stipulated
ideal channel (not merely prior bound tightening), not a globally optimal
CSS code, hardware or noisy logical gate proof.

Explicit weight11 physical X logical witness9304757888769589760, sites
[9,21,24,27,30,42,45,48,53,56,63], syndrome0, logical char183.
Disjoint wt5 mask1226834432 vs wt6 mask9304757887542755328 share
X syndrome2892153590, chars1815/1952 XOR183. Minimumweight chooses wt5;
not universally correctable at wt6 or wt7. Physical radius5 proven.
Z nontrivial logical distance remains≥7 from active component, not exact
actual distance asserted.

## Actual compact virtual validation and scope

Actual GTC MultiCSSSector on selected transformed 64/12 geometry, one
arbitrary complex 4096-amplitude state, bounded radius3 decoder, independent
affine amplitude queries and undetected logical control. Receipt includes
exact GTC head/hash. The independent physical minimumweight≤7 decoder
can be implemented by trying each physical syndrome-column removal when
≤6 decoder abstains, then restoring the bit and verifying original syndrome
and weight. For any actual error wt≤7, some removal yields wt≤6, so a
minimum-weight candidate at most that error's weight is available; fixed
deterministic ties suffice for the union proof. Native implementation and
execution can be validated separately; the compact virtual check here is
not the full physical minimumweight≤7 decoder or noisy extraction.
Previous noisy-circuit and model claims cannot transfer automatically.

## Reproduce

From repository geometry directory using GTC source on PYTHONPATH, NumPy,
g++ with OpenMP:

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 python qec64_parity_next910.py
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_qec64_parity_next910
```

Default CLI generates exact component files and physical direct enumerations.
Optional `--reuse-artifacts` verifies aggregation of separately executed
local component runs; source seed masks, ranking/count digests and all
48 final direct weights stored in the receipt. No remote writes, production,
stage or competition submission changes.

Validation completed on GTC `bb2beb44f2a2a848d7f5254d490edab58229fd6b`,
MultiCSSSector engine SHA256
`290839e4d4eca465d34890f7c56a362f4cff5d8a1b9a1c713243b5c612a755ad`.
352/352 ideal recovery cases (192 singles,80 doubles,80 triples) on one
arbitrary 4096-complex-amplitude state with zero measured infidelity;
512 affine amplitude queries and a true undetected logical control.
Four focused tests pass (5.917s): exact full selected Z quotient oracle,
independent reduced-universe brute pair coefficients through weight7,
actual direct witness, exact interval and bounded search counts. All
component screens and final aggregation executed locally.
