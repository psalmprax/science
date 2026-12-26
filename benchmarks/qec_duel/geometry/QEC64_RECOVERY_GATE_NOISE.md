# Physical Pauli recovery synthesis and modeled recovery-gate faults

Opt-in follow-up to the frozen noisy-extraction circuits from APEDP `f80aa3149783b24f35122d35ecf992c0626b7b75`. Addresses a separate limitation: a syndrome decoder previously returned only a stabilizer-coset label, and recovery operations were assumed ideal. This experiment supplies physical one-qubit Pauli correction masks **and models their output faults**. It uses the frozen observed-only <=1 extraction-fault MAP decoder to isolate recovery implementation cost and noise, not the new indexed two-fault decoder.

## Lift a coset to a physical correction

For the 64-data/one-logical CSS code, the 65-bit class consists of 63 check commutations and two logical characters. Build a full-rank binary right inverse from all 128 physical single X/Z labels. Any desired coset can now be lifted into a concrete X/Z bitmask, verified by recomputing its full class exactly. A weight<=2 data-Pauli lookup avoids unnecessarily heavy correction for common classes. Otherwise use the right inverse followed by strictly weight-decreasing stabilizer multiplication. This is a deterministic representative, **not** a global minimum-weight search.

A nonzero Pauli at each site is one intended one-qubit correction gate. No entanglers, classical decoder latency, scheduling/readout time or hardware compilation are assumed. All 65 target basis labels and seeded two-site challenges are independently tested in each arm. A zero-observation correction is identity by the frozen decoder convention.

| Circuit (3 noisy extraction rounds) | Maximum chosen recovery gates | Mean gates conditional on a single extraction fault |
|---|---:|---:|
| Incumbent ascending | 16 | 1.004 |
| Incumbent interleaved X-check | 18 | 0.967 |
| Incumbent combined | 19 | 0.578 |
| Cyclic combined | 30 | 2.709 |

The new cyclic extraction schedule entails more expensive Pauli corrections under this simple lift. That tradeoff is recorded instead of ignored.

## Exact recovery-noise extension

For any decoded observation choose its physical Pauli mask. Each applied correction gate is independently faulty with probability p_R, applying one of X/Y/Z uniformly after the intended gate. A Pauli fault's final full-coset signature is independent of intended Pauli order up to global phase. Enumerate 0/1 extraction-fault histories; for each observed class aggregate counts by correction weight w, including failure with zero recovery faults and failure for every single recovery-gate Pauli. The exact conditional weights are (1-p_R)^w and p_R(1-p_R)^(w-1)/3. The known no-extraction-fault branch uses identity recovery. Sum exact extraction and recovery probability masses; bound all omitted >=2 extraction or >=2 conditional recovery events conservatively. This gives a rigorous interval for the specified fixed decoder protocol, **not** an optimal general multi-fault circuit decoder.

| Uniform extraction p | Recovery gate p_R | Guaranteed reduction in observed-only recovery failure vs best tested incumbent |
|---:|---:|---:|
| 1e-7 | 1e-7 | 39.59% |
| 1e-7 | 5e-7 | 39.59% |
| 1e-5 | 1e-5 | 23.37% |
| 1e-5 | 5e-5 | 23.31% |

The cyclic schedule retains a strict modeled advantage at all four parameter pairs **despite** its greater correction weight, under these low independent gate-fault assumptions. These are not empirical hardware measurements. The two-fault decoder is evaluated separately and a joint multi-fault extraction plus recovery-gate implementation remains to be validated; recovery gate scheduling/connectivity, hardware-calibrated errors, leakage, higher-order faults and unknown-state fault-tolerant logical operations remain open.

## Reproduce

From the geometry directory:
```sh
python qec64_recovery_lift.py
python -m unittest test_qec64_recovery_lift -v
```
The [receipt](qec64-recovery-lift.json) preserves exact count histograms, correction-weight distributions and rigorous interval results. A separate exact toy probability oracle tests conditional recovery risk. No stage/default or earlier frozen benchmark is changed.
