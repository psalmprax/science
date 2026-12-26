# Circuit-witness physical recovery optimization

This opt-in experiment builds on APEDP `4f7598bc1e84c99bb39b6b0a6ef7c35f83f83967` (indexed 0/1/2 decoder, noisy extraction and physical Pauli lifting). It does not replace the frozen noisy benchmark or change the decoded coset or logical state target.

## Full physical masks and cheaper corrections

Backward-propagate the full 128-bit X/Z physical residual mask through each of the actual 127-wire Clifford extraction circuits, with reset/readout removing the measured ancilla's residual mask. Compare **every** resulting mask's 65-bit data coset with the earlier independently certified signature. The four three-round arms contain 110,655 single Pauli outcomes in total (22,851+22,851+29,268+35,685). An independent forward physical-mask oracle checks seeded single and double faults.

For any requested recovery class, retain the previous exact 0/1/2 physical data-Pauli lookup and Gaussian-elimination lift; then consider the minimum-weight actual single-circuit residual witness in that class and XOR combinations of two retained witness representatives (only one retained per input coset), followed by strictly decreasing stabilizer multiplication. Select lower weight with deterministic tie breaking. Because the old representative is always admitted, physical recovery weight cannot regress. This is a bounded search rather than a global minimum-weight representative proof.

For the previously frozen observed-only <=1 extraction decoder, compare actual Pauli masks on equal observations and likelihoods, including model recovery-gate faults. Each nonzero site is one physical Pauli correction gate; the exact zero/single-extraction and zero/single-recovery risk calculation is unchanged.

| Cyclic combined circuit | Prior lift | Circuit-witness lift |
|---|---:|---:|
| Mean recovery gates conditional on a single extraction event | 2.70903 | **1.21769** |
| Maximum correction gates | 30 | **13** |
| Observations with strictly lower weight | — | 5,551 |

That is a 55.05% mean gate reduction; the newly chosen physical recovery cost remains higher than the strongest incumbent in some arms. At extraction p=1e-5 and modeled recovery p_R=5e-5, the new cyclic protocol failure upper bound is 0.00488615746, and the strongest tested **also optimized** incumbent lower bound is 0.00637570636, giving 23.36% conservative improvement. These are exact bounded protocol probabilities, not measured hardware rates; the risk advantage is modestly improved over the previous lift.

## Joint indexed two-fault decoder + optimized physical lift

Use the same physical circuits, exact indexed <=2 per-observation MAP decoder at extraction p=1e-5, and a fresh fixed seed 261231 for 2,000 uniformly sampled distinct-location fault pairs in each of four arms. Retain the same chosen target in both recovery-lift arms. For each sample calculate the exact conditional risk from zero or one stochastic Pauli recovery-gate fault at p_R=p,5p,20p and add the exact conditional omitted >=2 recovery-gate tail. The aggregate conditional extraction-two risk is **sampled**, not a rigorous unconditional decoder-rate interval.

| Cyclic combined, 2,000 held-out pair cases | Prior lift | Circuit-witness lift |
|---|---:|---:|
| Same indexed-decoder failures before recovery-gate noise | 354 | 354 |
| Mean intended recovery gates | 6.1185 | **2.454** |
| Maximum intended recovery gates | 31 | **19** |
| Frames with strictly reduced gate count | — | 603 |

The matched mean saving is 59.89%. At p_R=5e-5, the conditional sampled risk bounds are [0.1772752087,0.1772753305] versus [0.1771094045,0.1771094151] for the same extraction sample. This small gate-noise change is **not** a general statistically established reduction in overall failure; the large deterministic gate-count reduction is the main result. The indexed decoder, target choices, and single-fault guarantees are unchanged.

## Reproduce

From the geometry directory:
```sh
python qec64_witness_recovery.py
python qec64_joint_witness.py
python -m unittest test_qec64_witness_recovery -v
```
Receipts: [single-fault recovery](qec64-witness-recovery.json), [joint decoder sample](qec64-joint-witness.json). The class/witness mapping, independent forward masks, non-regression and exact recovery bound are covered by tests. Hardware routing, few-qubit native gates, calibrated noise, higher-order recovery and arbitrary state physical fault tolerance remain outstanding.
