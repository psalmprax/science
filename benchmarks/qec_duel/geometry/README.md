# AXIOM geometric QEC discovery: code-capacity research

26 December 2026. Research-only continuation of APEDP's existing QEC duel, not a change to its frozen task contract, default or admission gates. SCIENTIA-X's finite-field tensor contraction is used to construct the cyclic CSS geometry; independent APEDP exact maximum-likelihood code-capacity evaluators verify CSS distance and error rates. The non-CSS search uses finite symplectic geometry and an independently written exact integer tail-bounded evaluator. All candidates use 15 data qubits, 3 logical qubits and 12 independent syndrome checks. Assume perfect syndrome, independent physical sites and independent X/Z components with pX=0.001, pZ=0.0001 unless explicitly marked otherwise.

## Result and adversarial baseline

| Code or orientation | Logical failure probability | Distance |
|---|---:|---:|
| APEDP original: three independent five-qubit perfect codes; all 7,776 block local Clifford orientations exactly screened | 2.26068039298e-5 | 3 |
| Cyclic asymmetric CSS / BCH-family candidate | 1.366563996e-6 | X=5, Z=3 |
| Published Grassl [[15,3,5]], original orientation | [9.40327717018e-8, 9.40375617437e-8] | 5 |
| Selected local-Clifford orientation of the same Grassl code | **[4.65060606438e-8, 4.65108506857e-8]** | 5 |

The first cyclic CSS search examined 19 cyclic coordinate spaces / 6 commuting rank pairs / 4 distance-admitted pairs. A second exhaustive enumeration of all 11,811 3D logical subspaces of the fixed simplex CSS quotient scored the whole family using float ML coset masses; its best candidate matches the BCH-family failure rate within numerical tolerance, and its finalist was checked independently by APEDP. This does not certify the minimum among all stabilizer codes. The symmetric published comparator is stronger than the asymmetric result under the target channel.

The final orientation search starts from the explicit stabilizer matrix published by [Markus Grassl's code tables](https://www.codetables.de/QECC/QECC.php?k=3&n=15&q=4), which documents distance 5 for this parameter pair. The six local axis permutations preserve the symplectic commutation form and Pauli support. Twenty-four deterministic-seed restarts evaluated 6,713 distinct orientations on a weight<=3 likelihood screen. Six finalists were checked with exact integer mass over 123,841 weight<=4 Pauli patterns; the omitted probability mass is at most 4.79004194444e-12 at the target channel. A separately implemented least-significant-pivot coset quotient independently reproduced both bounds and verified rank 12, stabilizer order 4096 and distance exactly 5 (found explicit weight-5 logical witness; checked every lower-weight Pauli). The selected orientation is a guaranteed **2.0217x** improvement over the original published orientation, and **486.05x** vs APEDP's original five-qubit block baseline, measured as whole-payload ideal logical failure. It is an equivalent code with a noise-tailored orientation, not a novel stabilizer code, new code-distance record or universal optimum over 6^15 orientations.

## Sensitivity and physical overhead

Independent fixed-orientation comparisons (conservative bounds for ratio published/selected):

- pX=.0001, pZ=.00001: at least 2.0547x.
- pX=.001, pZ=.001: at least 1.0318x.
- pX=.01, pZ=.001: at least 1.7791x (looser high-noise tail bound).
- Reversed bias pX=.0001, pZ=.001: selected orientation is worse (~19.4% higher failure). Re-selecting on a new channel is a separate task, not a holdout win.

The cyclic CSS candidate's exact correlated-Y channel stress (per-site pY varied with fixed X/Z marginals) is reported in `correlated_qec.json`, separate from the final orientation. Minimum-total-support generating bases, found by exact enumeration of a stabilizer subgroup followed by matroid-greedy selection, have 48 total support for three five-qubit blocks, 64 for the asymmetric CSS and 96 for either published or selected Grassl orientation. The original published generator list has support 104. This count is a syndrome-extraction cost proxy, not a complete fault-tolerant schedule. Equal data-qubit count does **not** mean equal gate, ancilla, depth, measurement or energy cost. No circuit-noise threshold, noisy repeated cycle, decoder runtime advantage, hardware performance, or original code family has been established. A longer term promotion gate must compare verified preparation, syndrome extraction and decoding under a matched fault model, circuit cost, connectivity and multiple independently predeclared channels. No production, competition or governance changes.

## Reproduction

Run in this directory with `PYTHONPATH` pointing to the root `science` repository and sibling `non-neural-program-search/src` (SCIENTIA-X). Python 3.12 and NumPy 2.3.5. `python qec_study.py` generates the cyclic-family comparison and exact five-block orientation result; `python exact_five_axis.py` independently verifies the five-block result; `python correlated_qec.py` produces the CSS Y-correlation and minimal-weight generator report; `python css_subspace_search.py` runs the simplex logical-subspace search; `python grassl_compare.py` checks the stronger published comparator and the asymmetric candidate; `python orient_search.py` searches the known code's local orientations; `python grassl_verify.py` independently verifies the fixed selected orientation and distance. Each script writes its corresponding JSON receipt in its working directory. Reproduce in a separate scratch directory if preserving the checked receipts. `python -m unittest discover -s . -p 'test_*.py'` tests finite-field contraction, exact coset arithmetic, invalid stabilizers, subspace counts, the selected code orientation, minimum generator weights and independent exact error bounds. The single-code comparison uses only standard stabilizer algebra and public reference data; no published invention is claimed as new.

**Follow-up:** [Distance-preserving nonlocal Clifford neighborhood](FOLLOWUP.md) further reduces the prior selected ideal logical failure by at least 1.78%, with a 12.5% lower minimum stabilizer support. It retains [[15,3,5]] and remains research-only.

**Higher-order follow-up:** [Code and extraction-circuit audit](HIGHER_ORDER.md) discovers a further 8.53% ideal-syndrome failure reduction, verifies a seven-layer ideal extraction schedule, and checks preparation, idle, measurement and up to two independent location faults in a two-round model. Recovery failure improves without an ideal final syndrome; perfect-terminal logical failure bounds overlap. No hardware or threshold claim.

**Frozen extraction benchmark v1:** [QEC extraction benchmark](QEC_EXTRACTION_BENCHMARK_V1.md) fixes the single jointly improved degree-7 basis and mixed two-round schedule, its source hashes, admission comparison and opt-in exact replay. See [elementary-gate redesign](ELEMENTARY_TEMPORAL.md) for the complete prior study and limitations.

**Virtual quantum execution:** [Encoded virtual quantum computer](ENCODED_VIRTUAL.md) uses the frozen candidate's actual 15-qubit code and ideal extraction schedule for three logical qubits. The independent AXIOM-GTC [sparse/tensor-network benchmark](https://github.com/psalmprax/axiom-gtc/blob/a52430383baaf447fddb3c5de8d7a8bf6d11657c/docs/VIRTUAL_QUANTUM_BENCHMARK.md) exercises structured physical-state simulation up to 64 qubits; neither result is a real hardware or general 64-logical-qubit claim.

**64-qubit candidate search:** [Virtual asymmetric QEC discovery](QEC64_VIRTUAL_DISCOVERY.md) preserves the frozen benchmark and independently compares matched 64-data/one-logical unequal repetition codes using actual AXIOM-GTC MPS states and exact code-capacity scores.

**Cyclic QEC follow-up:** [Cyclic CSS discovery](QEC64_CYCLIC_DISCOVERY.md) evaluates two different root-defined code constructions and 62 logical quotient choices after [local-H screening](LOCAL_AXIS_QEC.md) did not improve the prior code. The resulting ideal-channel bound is at least 2.46875× lower than the matched allocated-64 reference.

**Frozen cyclic CSS benchmark v1:** [Allocated-64 code-capacity reference](QEC64_CYCLIC_BENCHMARK_V1.md) freezes the selected full cyclic stabilizers, 62-choice search receipt, independent exact probability endpoints and matched comparison rule. It is separate from the earlier extraction and virtual-runtime benchmarks.

**Cyclic extraction implementation:** [Exact minimum-support basis and combined schedule](CYCLIC_EXTRACTION_BASIS.md) preserves the frozen cyclic-code benchmark, and [modeled noisy extraction](QEC64_NOISY_EXTRACTION.md) compares seven explicit circuit arms with exact single-fault bounds and conditional two-fault diagnostics. The [GTC code-sector optimization](https://github.com/psalmprax/axiom-gtc/blob/dc11ada12d7798e27bcbcd817ee48a290a9ca851/docs/QEC64_CYCLIC_CSS_SECTOR_OPTIMIZATION.md) separately benchmarks compact cyclic CSS queries; no hardware claim.

**Frozen noisy extraction benchmark v1:** [127-allocated elementary extraction reference](QEC64_NOISY_BENCHMARK_V1.md) fixes all seven arms, two round counts, exact single-location risk/tail bounds, conditional two-fault negative controls and independent replay. Separate from the prior ideal data-only cyclic CSS benchmark.

**Decoder and modeled-noise follow-up:** [indexed two-fault MAP](QEC64_MULTIFAULT.md), [heterogeneous/correlated noise and noisy destructive readout](QEC64_NOISE_STRESS.md), and [physical Pauli recovery lift with recovery-gate noise](QEC64_RECOVERY_GATE_NOISE.md) extend the frozen model without changing it. The [native cyclic simulator executable](https://github.com/psalmprax/axiom-gtc/blob/fc92e33e0c4e0645009e5d03c9249d63c7413e76/native/css64/README.md) is a reproducible Linux x86-64 build.

**Joint noisy correction:** [weighted indexed decoder, correlated events and noisy readout](QEC64_WEIGHTED_MULTIFAULT.md), [joint physical recovery audit](QEC64_JOINT_RECOVERY.md), and [circuit-witness gate reduction](QEC64_WITNESS_RECOVERY.md) retain the frozen benchmark and add separate joint evidence.

**QEC equation ledger:** [Exact stabilizer equations, matched textbook-style reference and weighted decoder comparison](QEC_EQUATION_COMPARISON_LEDGER.md) preserves the actual polynomial/mask data and exact score boundaries with an independently checked numeric register.

**Expanded code-family discovery:** [exact root-interval and quotient search, independent tightened risk and virtual validation](QEC64_ROOT_FAMILY_DISCOVERY.md) is a new ideal-syndrome candidate; the [CNOT-shear study](QEC64_SHEAR_SEARCH.md) is a separately verified smaller improvement over the old code. Neither replaces any frozen noisy-extraction benchmark.
