# Heterogeneous and correlated modeled noise, plus noisy terminal logical readout

Opt-in research extension of the actual extraction schedules published at APEDP `f80aa3149783b24f35122d35ecf992c0626b7b75`. All 64 allocated data coordinates, 63 dedicated extraction ancillas, three extraction rounds, check matrices and CNOT layer sequences remain unchanged. Compare cyclic combined against the original incumbent ascending, improved interleaved incumbent and matched combined-axis incumbent schedules. No stage/default/physical hardware claim.

## Exact 0/1 independent-event channel

For each active circuit location, specify an independent Bernoulli event with rate p_i rather than the earlier equal p. CNOT faults are uniform among the 15 nonidentity Paulis, idle faults uniform among XYZ, and preparation/readout events flip the ideal sign. If every location is fault-free the mass is P_0 = product(1-p_i). An individual outcome at location i has mass P_0 * p_i / ((1-p_i)*number_of_outcomes). Aggregate these exact rational odds by syndrome history and recovery class; include the no-fault mass and select each maximum class. The exact mass excluded by truncating at one event is 1-P_0*(1+sum_i p_i/(1-p_i)). These bounds apply to the minimum full-model decoder risk: the optimum on the truncated submeasure lower bounds it, and using the truncated MAP choice on the full measure upper bounds it by adding the omitted mass.

Prespecified relative rates (all times base p, simulated at 1e-7 and 1e-5):

| Model | CNOT | Idle | Preparation | Readout | Adjacent idle-pair shock |
|---|---:|---:|---:|---:|---:|
| Uniform | 1 | 1 | 1 | 1 | 0 |
| Gate/readout dominated | 1 | 0.1 | 3 | 5 | 0 |
| Idle dominated | 1 | 5 | 1 | 1 | 0 |
| Correlated idle pairs | 1 | 0.1 | 3 | 5 | 0.2 |

The last row adds an independent *event* channel for each simultaneously idle neighboring data-coordinate pair in each layer: with probability 0.2p, apply equally probable XX or ZZ on that pair. This is correlated physical Pauli impacts, not two independent location faults; it is a simple hypothetical adjacency model, not a calibrated device geometry. Event overlaps are allowed, and all >=2 independent events are bounded conservatively. Independent forward propagation verifies 40 sampled correlated-pair signatures per circuit against the suffix XOR representation. In the uniform channel the old frozen extraction bounds are reproduced exactly at the overlapping base rate.

## Noisy-extraction stress results (observed-only full residual-coset recovery)

At p=1e-7, compare the cyclic interval upper bound against the smallest incumbent lower bound among three tested schedules.

| Noise model | Conservative improvement |
|---|---:|
| Uniform | 39.59% lower |
| Gate/readout dominated | 7.68% lower |
| Idle dominated | 47.67% lower |
| Correlated idle pairs | 16.16% lower |

At p=1e-5 the uniform case still strictly improves by at least 23.38%. For the other three models the intervals overlap under this first-order truncation, so there is no provable superiority there. Separate perfect-terminal task intervals overlap at both rates; zero first-order failure does not establish a general optimum.

## Operational destructive terminal measurement under readout faults

After the noisy syndrome history, model a final physical measurement of every data coordinate in Z or X basis. Add 64 independent sign-flip readout locations using each profile's readout rate. For an unknown logical basis bit (equal bit priors), the syndrome checks measurable in that basis are parity functions of these physical outcomes; the raw logical parity is the true bit plus the corresponding logical Pauli character of the residual/readout frame. Decode that bit flip from the prior noisy check history and the terminal same-basis stabilizer parities. The other basis checks are **not** magically perfect or observed. This is a classical logical-basis readout error metric for a CSS memory, distinct from full quantum-state recovery.

The combined cyclic arm has zero single-event logical-bit ambiguity in both logical X and Z terminal readouts in every tested profile, including the paired shocks. A stronger incumbent also has zero in these tests: intervals overlap, and no comparative logical-readout advantage is established. Tests independently verify every appended terminal sign-flip location maps into its physical same-basis syndrome and logical witness.

Hardware-calibrated heterogeneous rates, realistic correlations/leakage, coherent faults, multi-event readout decoder, quantum-state recovery, realistic recovery gates, logical-gadget and threshold validation remain open. Noisy destructive readout is not a replacement for a terminal quantum correction gadget.

## Replay

From the geometry directory:
```sh
python qec64_noise_stress.py
python -m unittest test_qec64_noise_stress -v
```
The [receipt](qec64-noise-stress.json) preserves all cases and independent checks. No external hardware, production, governance or official competition change is made.
