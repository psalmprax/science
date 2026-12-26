# Frozen 127-allocated noisy extraction benchmark v1

**Research reference only.** This fixes the already-observed seven-arm elementary extraction evidence in [QEC64_NOISY_EXTRACTION.md](QEC64_NOISY_EXTRACTION.md) at APEDP draft PR #103 commit `f80aa3149783b24f35122d35ecf992c0626b7b75`, tree `9874c6264db18a1106b5e58d900b599a4608c7a0`. It is a retrospective reference freeze, not a pre-registered blind result, deployed decoder or hardware threshold. Existing ideal data-only and virtual runtime benchmarks remain unchanged.

Machine-readable identity: [qec64-noisy-benchmark-v1.json](qec64-noisy-benchmark-v1.json), SHA-256 `c30ef66a8a20f7f6a4b4a274be14126946b1dddb09e436083ee1ce37f2b6fa78`. It includes all seven complete check matrices and logical witnesses, both combined layer lists (15/19), the schedule digests for every arm and both round counts, all original outcome and conditional sample receipts, and 13 source/receipt SHA-256s. Exactly 14 circuit rows, 28 task rows, and 56 exact endpoints are pinned; each endpoint stores separate exact lower, upper and omitted-tail digests alongside L, F, and rational p.

## Fixed benchmark

Both candidates allocate 64 data coordinates (cyclic 63 active + 1 fixed spectator), 63 dedicated syndrome ancillas, **127 allocated physical qubits**, exactly one logical. The modeled data/ancilla locations are counted identically: every data site and every prepared active phase ancilla has an idle location when otherwise unused; unprepared/reset ancillas are inactive. Combined schedules activate all 127 sites. Independent uniform active-location Bernoulli faults at p=1e-7 or p=1e-8; CNOT uniform 15 nonidentity Paulis, idle uniform X/Y/Z, prep/readout sign flip. Direct parity preparation/readout is assumed; no physical routing, gate-duration or heterogeneous fault model.

Three rounds, p=1e-8 (rounded for display only):

| Arm | Support/round | Ticks | Locations | Observed-only interval | Perfect-terminal interval |
|---|---:|---:|---:|---:|---:|
| Original cyclic | 882 |174|13971|[2.886130e-5,2.887106e-5]|[0,9.757835e-9]|
| Incumbent ascending |223|75|5193|[6.712984e-6,6.714333e-6]|[5.039738e-7,5.053219e-7]|
| Cyclic min-support greedy |630|114|8997|[1.819769e-5,1.820175e-5]|[0,4.046608e-9]|
| Cyclic min-support balanced |630|81|5583|[7.452250e-6,7.453809e-6]|[0,1.558158e-9]|
| Incumbent interleaved |223|75|5193|[7.033634e-6,7.034983e-6]|[0,1.348057e-9]|
| **Cyclic combined benchmark** |630|51|4587|[4.044481e-6,4.045533e-6]|[0,1.051767e-9]|
| Incumbent combined |223|63|7332|[1.085387e-5,1.085656e-5]|[0,2.687414e-9]|

The single selected positive candidate is the 15-layer cyclic combined parity-zero schedule. The incumbent also has its 19-layer combined-depth lower-bound schedule. Independent ideal CNOT basis conjugation checks all 254 generators against separated scheduling. At both fixed p values, cyclic combined has a strict observed-only interval improvement over all three tested incumbent arms, while using fewer modeled active locations. At p=1e-8 conservative reductions are **39.7357%**, **42.4830%**, and **62.7273%** respectively for ascending, interleaved, and combined incumbent. At p=1e-7 the reductions are 39.5914%, 42.3453%, 62.6308%. There is no perfect-terminal superiority established against the stronger interleaved and combined incumbent controls: intervals overlap.

Observed-only recovery uses the real noisy syndrome history and targets the complete terminal syndrome/logical coset. Perfect-terminal additionally grants a separate noiseless final syndrome, targeting logical class only; this notional terminal readout is not charged in circuit cost. Do not mix the two tasks.

## Exact one-location bounds versus two-location diagnostic

For each arm/round/task and rate, L is the exact number of active locations and F the integer failing class mass in units of 1/15. All zero/single-location events are exact, and an achievable fixed truncated decoder's risk lies in the interval with lower `F/15*p*(1-p)^(L-1)` and upper lower plus the exact omitted tail `1-(1-p)^L-L*p*(1-p)^(L-1)`. Zero fault dominates all single-event mass at the two rates. Across fourteen circuits the original enumeration includes 361,536 single Pauli outcomes. All exact reduced Fraction endpoints are frozen by a canonical binary numerator/denominator SHA-256, with each unsigned big-endian integer length-prefixed by eight big-endian bytes. The exact formula and F,L,p reconstruct the rational values; rounded decimal intervals are secondary and are checked too.

The exactly-two-location diagnostic freezes the decoder built from <=1 faults, samples two distinct locations uniformly and each allowed Pauli outcome uniformly, uses seed 261226 and 2,000 samples per circuit/task, defaults unknown nonzero observations to target zero, and resolves known observation ties to the smallest target. It is conditional, not a full-channel failure estimate or a trained two-fault decoder. On the stronger three-round terminal task, cyclic combined has 768 failures/2,000 versus 473 for interleaved incumbent and 320 for combined incumbent, with 1,830/1,900/1,508 unseen observations respectively. These negative results remain frozen rather than being relabeled as a successful multi-fault decoder.

## Reproduce the frozen reference

Run from the geometry directory (standard-library Python; do not use -O because the original checker uses assertions):

```sh
python replay_qec64_noisy_benchmark.py
python -m unittest test_qec64_noisy_benchmark test_qec64_noisy_extraction -v
# Optional original full forward sample replay:
python replay_qec64_noisy_benchmark.py --full-forward
```

The opt-in gate first validates manifest and evidence hashes. It independently verifies check rank/commutation/logical witnesses and same subgroup under basis substitutions, validates exact active site coverage and complete disjoint scheduling, checks combined ideal basis action, enumerates all single-location signatures, independently recomputes exact class mass and interval hashes, and repeats all fixed conditional two-location samples. The default independently checks a smaller deterministic set of forward-propagated single and double faults; --full-forward repeats the original 17,928 single and 560 double forward checks. Mutation tests reject changed evidence, invalid logical/subgroup, omitted idle/wrong readout, invalid fault cardinality, and wrong-channel or overlapping bounds. The gate never changes production behavior.

## Future matched comparisons

Use the cyclic combined arm above as the frozen noisy extraction incumbent. The primary matched research comparison is three rounds, observed-only recovery, both fixed p rates, same 64 allocated data plus 63 dedicated ancilla budget, one logical, same active-location fault contract. A strict improvement requires a separately verified candidate upper risk bound **below the incumbent lower bound at both rates**, counting all idles and circuit costs. Report round-one and the separate perfect-terminal mode, all resource counts, and any negative controls. Intervals that overlap are inconclusive; never combine independently optimized tasks into a joint claim. A new multi-fault decoder, higher-order exact enumeration or new hardware channel must be evaluated separately against this frozen baseline and explicitly state any changed decoder or model contract. No silent replacement of this manifest, earlier benchmarks, default routes, thresholds or governance.

No hardware-specific channel, cross-talk, leakage, correlated faults, amplitude damping, real timing/connectivity, noisy recovery circuit, arbitrary long-run behavior, quantum threshold or official quantum competition advantage is established.
