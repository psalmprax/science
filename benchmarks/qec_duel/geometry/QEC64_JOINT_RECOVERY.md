# Joint indexed two-fault decoding and physical noisy Pauli recovery

Research-only extension from APEDP `4f7598bc1e84c99bb39b6b0a6ef7c35f83f83967`. It combines the already implemented indexed two-fault posterior and physical Pauli lifting **in one matched experiment**. The existing frozen noisy extraction benchmark and prior decoders remain unchanged. Actual masks are computed and checked, including concrete X/Y/Z recovery gate lists for held-out histories; no physical hardware or timing certification.

## Matched model

All four three-round comparators are regenerated from the frozen source schedules: cyclic combined, incumbent ascending, incumbent interleaved, incumbent combined, all 64 allocated data plus 63 dedicated syndrome ancillas, one logical. Same IID active-location Pauli extraction noise. Observed-only decoding uses just three actual noisy syndrome histories and targets the complete 65-bit final data coset (63 syndrome bits and two logical characters). No free perfect terminal measurement is granted.

Use exact 0/1/2 extraction-event indexed posterior at each requested history, and choose its MAP full coset. The baseline uses the old 0/1 posterior. Ties choose the smallest coset; zero observed history chooses zero. A deterministic exact GF(2) right inverse then returns a physical X and Z bitmask. Prefer minimum exact weight<=2 representatives, otherwise solve and greedily reduce by stabilizers, as in the previous recovery implementation. Check the physical mask against all 63 check commutations and both logical witnesses. A site with both X and Z components receives one Y Pauli gate (global phase irrelevant). Each nonidentity correction site has independent probability pR of a uniformly random post-gate X/Y/Z output error; one gate per site. This is a modeled physical Pauli recovery command stream, not hardware pulse implementation; recovery routing, idle, actual measurement/feed-forward time and native gate decompositions are not modeled.

The new exact comparison fixes extraction p=1e-8,1e-7,1e-5 and recovery ratios pR/p=0,1,5,20. Every zero/single-extraction history is exhaustively evaluated, using the existing conservative margin acceleration only when provably unchanged. Zero input history has no gates and zero fault. All four circuits preserve the exact old and new **single-extraction full-coset failure units**: 6067, 10070, 10551, 16282. Changes among tied histories may alter logical-character errors and recovery gate counts, so the exact same scalar single-fault failure mass is not a claim that every decoded action is identical.

## Fresh conditional-two evidence

Fresh independent fixed seed 261231, 2,000 exactly-two-distinct-location pairs per arm, independently uniform allowed outcomes, no fitting on sampled labels. First 128 per arm replayed by an independent forward physical Pauli circuit (512 checks); every actual pair target has nonzero exact pair posterior. The same observations are evaluated under all three rates; repeated rates are not independent samples. Concrete recovery masks and command lists for the first eight samples/arm are retained in the receipt, along with digests of all distinct physical recovery representatives independently verified.

| Arm | Old → indexed ideal full-coset failures /2,000 | Old → indexed mean recovery Pauli gates | Indexed max gates | Old → indexed logical-character mismatch | Old → indexed syndrome-clear logical failure |
|---|---:|---:|---:|---:|---:|
| Cyclic combined |1777 → 354|0.494 → 6.1185|31|817 → 137|0 → 0|
| Incumbent ascending |1884 → 517|0.1855 → 1.8975|17|537 → 194|5 → 32|
| Incumbent interleaved |1884 → 508|0.195 → 1.9065|26|468 → 108|0 → 0|
| Incumbent combined |1410 → 575|0.2615 → 1.1225|19|300 → 108|0 → 0|

The cyclic sample ideal full-coset failure falls 88.85% to 17.70% (80.08% fewer sampled failures). The cyclic correction overhead is materially heavier than the incumbents: mean 6.1185 versus 1.8975 for the best rigorous incumbent at the tested rates. Logical-character mismatch means residual commutation with fixed X/Z representatives; when the syndrome is nonzero it is not an undetectable logical error. The syndrome-clear logical metric is a physically distinct residual error class, not the same as the full-coset target. The cyclic observed-only advantage does not establish a general advantage on logical-character mismatch (interleaved and combined incumbent have lower sampled counts) or a zero true logical error probability. Zero observed samples do not certify zero risk.

## Recovery noise and rigorous bounds

For each extraction event of mass u and physical correction with w gates, exactly zero recovery faults has probability (1-pR)^w. Each of the 3w one-fault outcomes has probability pR(1-pR)^(w-1)/3. For each of these outcomes evaluate the resulting full Pauli coset, logical character, and syndrome-clear logical failure independently. Summing exact rational masses for zero/one extraction and zero/one recovery produces the exact lower endpoint. Charge *all* omitted >=2 extraction events and omitted >=2 recovery faults on one-extraction histories against its upper bound. This is a rigorous interval on the **fixed protocol**, not a universal optimal decoder bound. Zero extraction requires zero recovery gates by design.

For the conditional exactly-two extraction sample, use the same exact zero/one recovery fault probabilities analytically. Each sampled history therefore contributes a bounded lower risk, plus an upper risk including all remaining recovery tail. A simultaneous 95% Hoeffding union bound across four arms, three p values, four recovery ratios, two decoder policies, and three measured outcomes gives a confidence interval on the conditional-two expectation (two one-sided bounds per condition). The receipt separately reports this confidence interval scaled by exact P2 and the exact omitted >=3 extraction probability. It is not a deterministic full two-extraction-event proof; sampled event aggregate risk is never labeled exhaustive.

The strongest rigorous incumbent comparator is ascending at all twelve p×pR/p tested combinations. The joint cyclic protocol's rigorous full-coset upper bound is below its lower bound in all twelve:

| Extraction p | Recovery pR | Cyclic indexed rigorous interval | Best incumbent rigorous lower | Conservative reduction |
|---:|---:|---:|---:|---:|
|1e-8|0|[4.044481e-6,4.045533e-6]|6.712985e-6|39.7357%|
|1e-8|20p|[4.044505e-6,4.045557e-6]|6.712994e-6|39.7354%|
|1e-7|0|[4.042812e-5,4.053327e-5]|6.709849e-5|39.5914%|
|1e-7|20p|[4.043055e-5,4.053570e-5]|6.709939e-5|39.5886%|
|1e-5|0|[0.003863366337,0.004883561413]|0.006373669345|23.3791%|
|1e-5|20p|[0.003886491686,0.004906717804]|0.006382204098|23.1188%|

At p=1e-5, pR=20p, the cyclic joint simultaneous-95% sampled/full-tail interval is approximately [0.00401684,0.00412956]; this narrower statistical result is separate from the deterministic rigorous [0.00388649,0.00490672]. All other rate, ratio and metric rows, correction gate histograms, actual mask examples, fixed/regressed conditional pairs and recovery-tail probabilities appear in [qec64-joint-recovery.json](qec64-joint-recovery.json). Numerical rendering is binary64 after exact fractional probability calculation. No superiority over hardware, alternative decoders or noise models is inferred.

## Reproduction

```sh
python qec64_joint_recovery.py
python -m unittest test_qec64_joint_recovery test_qec64_multifault test_qec64_recovery_lift -v
```

The runner pins source receipt/code hashes in its result and regenerates existing frozen schedule digests. The fresh sample seed, rates and model remain fixed. Unit tests independently exercise concrete physical masks, exact small recovery-fault enumeration, exact indexed posterior bound preservation, and separate omitted-tail accounting. Full >=2 recovery-event enumeration, exhaustive aggregate two-extraction-event risk, decoder >=3, optimized circuit-witness recovery lifting integrated into this same joint protocol, realistic heterogeneous/correlated/noisy recovery, latency, idles and hardware validation remain open. No stage/default or earlier benchmark changes.

The separate [circuit-witness lift follow-up](QEC64_WITNESS_RECOVERY.md) subsequently reduces the correction weight on these same seeded uniform conditional-two histories; [weighted joint protocol](QEC64_WEIGHTED_MULTIFAULT.md) addresses the separate heterogeneous and correlated event channel. Neither is silently substituted into the baseline comparison above.
