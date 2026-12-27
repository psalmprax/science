# Independent virtual quantum computation — R1

APEDP's independent verifier does not import proposal/optimization code when establishing reference values. The oracle represents exact amplitudes in Z[√2,i]/2^k, distinct from the cyclotomic representations of the engines. Dense direct gate application has a hard 14-qubit cap. Large tests use specific closed-form GHZ, diagonal-graph, independent-product and invertible linear-tail identities; these are not dense arbitrary-state checks. The exact local rewrite verifier additionally proves commuting and replacement unitaries over every local basis state, checks receipt source/candidate digests, output relabeling and the complete ordered component projection.

## Source-bound independent challenger

52 fixed seeded circuits (including mixed non-Clifford entangling/interference controls and structured cases to 256 qubits), exact results:

| Backend | Exact cases | Exact query comparisons | Explicit resource stops |
| --- | ---: | ---: | ---: |
| GTC unfactored frame |45/52|1487|7|
| GTC factored frame |52/52|1576|0|
| SCIENTIA path elimination |52/52|1992|0|
| LOOP cached portfolio |52/52|890|0|
| LOOP local rewrite receipts |52/52|3032 exhaustive full small-basis checks|0|

Receipts pin the complete input, exact expected observations, source hashes and represented resource metrics. Omitted T controls distinguish phase-sensitive results. The 64/128-qubit H-T-H product preparation with connected linear output transform is an independent structured witness, not arbitrary width. Factorized frame uses 128/256 coefficient records there; the Cartesian product itself grows exponentially. The representation may lose tractability on general circuits and is explicitly bounded. Numbers are representation counts, not peak process RSS.

## Independent readout, sampling and fail-closed controls

- Component-table readout: 35 small circuits, all 3032 full basis probabilities and 1222 local exact table entries checked. Two 128-qubit structured Bell panels each have 64 components of width two, 256 table entries and five exact queried basis probabilities. Each 2048-sample panel had zero forbidden pair-parity outcomes; the largest per-pair deviation was 2.873 standard deviations. Width-cap sequential fallback and post-gate cache invalidation independently verified.
- Sampling: 2048 draws from a conditional entangled circuit for each GTC backend and three SCI full/reordered marginal panels. Exact probabilities compared separately from stochastic counts; conservative five-sigma check only. GTC T/CCX resource refusals preserve pre-call state; SCI query cap refuses explicitly.
- LOOP prepared cache: 64/128 product circuits reuse 63/127 identical local factors; two cold local queries and zero warm local executions. Input and returned-result mutation cannot poison snapshot; entangled output SWAP relabeling is exact. Deliberately invalid permutation and factor projection fail admission. Restricting all three execution caps yields BOUNDED_STOP rather than a fabricated result.

No assertion of general quantum advantage, arbitrary large entangled-state simulation, or performance superiority over independent external simulators is made. Local elapsed times are diagnostic only. A 128/256-qubit structured query is not equivalent to executing an arbitrary quantum program of that width or a quantum hardware experiment.

## Reproduction

From APEDP checkout, use sibling source directories on PYTHONPATH:
```sh
export PYTHONPATH=.:../axiom-ir-gtc/src:../scientia-ir/src:../axiom-ir-loop-r1
python scripts/verify_vqc_adaptive.py --help
python scripts/verify_vqc_sampling.py --help
python scripts/verify_vqc_portfolio_controls.py --help
python scripts/verify_vqc_component_readout.py --help
python -m unittest discover -s tests -p 'test_vqc_exact_oracle.py'
python -m unittest discover -s tests -p 'test_vqc_rewrite_verifier.py'
```

Use the command-line output argument reported by each script. Source SHA256s are in the checked-in JSON. Replay results are under benchmarks/quantum_compilation/virtual_vqc_*_r1.json.
Broad pre-existing VQC suite plus independent tests: 657 passed, 61 skipped, zero failures (102.57s); skips remain distinct from passes.
