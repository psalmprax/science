# R4 independent exact-query verification

R3 is preserved. R4 adds an independent dense batched verifier in
`apedp_dyn/vqc_batch_verifier.py`: probabilities are cached on an immutable
snapshot and Pauli correlations sharing one X mask are transformed by integer
Walsh-Hadamard butterflies in Z[√2,i]/2^k. For N=2^n, a complete sign-family
costs O(N log N) instead of O(N²) separate direct sums, plus bounded cache.
This accelerates validation, not universal simulation. The exact oracle remains
exponentially sized with its existing width cap. A repeated-factor verifier
binds the entire source, wire partition, local gate projection/order and
invertible CNOT/SWAP tail; repeated local programs are solved once, and their
amplitudes/Pauli signs and partial marginals are handled algebraically. It
rejects any cross-block preparation or nonlinear tail. Nonlinear monomial
tail transport is separately verified **for computational basis probabilities
only**, never for amplitudes or off-diagonal observables.

## Fresh source-bound challenger

The script seed is 202701041. Exact coefficient agreement, not floating-point
similarity, is the admission rule. The 21 dense mixed/interference circuits
cover 4–9 qubits, using phase, Y, CCX, CCZ, SWAP, post-magic H and duplicate
or reordered queries. Repeated 6/9/63/126/255-qubit circuits interleave
independent 3-qubit preparations under a shuffled physical wire map, followed
by connected linear bit transforms. At 255 qubits there are 85 blocks but
only two distinct dense solves. Large repeated panels explicitly include at
least 16 nonzero-amplitude labels in addition to random/zero cases; full
dense amplitude comparison is limited to 6/9-qubit cases. Larger results
match an independent original product-block/linear-tail reference.

| Verified arm | Exact comparisons / scope |
|---|---|
| GTC monolithic batch probability | 6,846 basis (incl post-H cache invalidation), 1,056 Pauli, 336 independent marginal entries |
| GTC factored batch | 3,462 basis, 24/24 cases incl three 128q structured states |
| SCIENTIA path core, final source | 513 amplitude/marginal/Pauli, 24/24 incl nonzero input basis |
| LOOP R4 | 6,720 dense cold/warm, 510 repeated nonlinear-suffix cold/warm/cache-mutation, 8 actual CLI |
| GTC affine sampler | 3,360 complete output probabilities reconstructed from exact fibers, 10,752 small seeded draws on nonzero support |
| SCIENTIA factor-local sampler | 3,072/3,072 independent same-seed labels, 960 exact marginals, nonzero input bases and interleaved wires |
| GTC batch CLI | 8 full exact independent basis checks |

The last frozen verification run recorded a local 71.84x median ratio in
matched dense Pauli verification (original scalar oracle vs new same-X-mask
Walsh batch, pre-existing dense states, 16–64 queries). Earlier replay:
68.54x. These are local timing diagnostics subject to workload and contention,
not end-to-end simulator comparisons. Construction and unrelated gates are not
included. No latency guarantee is made.

LOOP cold/repeated queries match exact expected probabilities; warm query
batches use zero backend compilations. Every large 63/126/255-qubit LOOP
panel includes 20 proven nonzero labels, avoiding vacuous all-zero tests.
Malformed cache tag, replacement identity, source phase, gate order, incomplete
partition, duplicate wires, cross-block gate, nonlinear output tail and
invalid query transport are rejected. Hard caps reject explicitly or use the
prior exact fallback. The affine sampler's independent verifier enumerates
all words satisfying its reported binary equations and checks every output
mass against dense direct gates. The 128-qubit GHZ panel had 1003 and 1045
samples on its two allowed outputs, zero forbidden outcomes. SCI seed replay
uses an independent exact full marginal and integer comparison of dyadic
intervals, not the SCI solver to produce expected labels.

## Separate QEC logical-readout control

The existing parity-twelve CSS code has 64 physical data qubits and 12 logical
qubits. An unchanged code and radius-two decoder handle 24 fixed Pauli-mask
ideal-syndrome cases. Independent parity checks verify syndrome and zero
residual logical masks for all cases; an undetectable logical phase control
changes state. Abstract logical circuit readout passes all 4096 basis
probabilities exactly; old scalar versus new batch 128 identical logical
queries over three trials gave local ratio of medians 97.76x. Physical recovery
is not part of this timing. No new code, code distance, circuit-level noisy
extraction, fault tolerance, or hardware advantage is asserted.

## Replay

All receipts live under `benchmarks/quantum_compilation/virtual_vqc_r4_*.json`.
From the APEDP checkout:
```sh
export PYTHONPATH=.:../axiom-ir-gtc/src:../scientia-ir/src:../axiom-ir-loop-r1
python scripts/verify_vqc_r4_batch.py --output /tmp/batch.json
python scripts/verify_vqc_r4_cross.py --output /tmp/cross.json
python scripts/verify_vqc_r4_loop.py --output /tmp/loop.json
python scripts/verify_vqc_r4_sampling.py --output /tmp/sampling.json
python scripts/verify_vqc_r4_scientia_sampling.py --output /tmp/scientia.json
python scripts/verify_vqc_r4_qec.py --output /tmp/qec.json
python tests/test_vqc_batch_verifier.py
```

Source SHAs are recorded in receipts. Explicitly limited cases are not
correctness passes. Represented coefficient counts and structured logical
width do not establish arbitrary state coverage, process peak memory, or
general quantum advantage. No remote publication was performed.
