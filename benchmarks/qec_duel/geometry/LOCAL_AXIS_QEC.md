# Local-H geometry search in the 64-data/one-logical Shor family

Research only, starting from APEDP QEC discovery head
`c81af34a702ba97c4336537f7873c98cae6c11cc` and the real AXIOM-GTC
CodeSector backend at `8dcb69a1fd7c0d35864100a0e993a2fcbd786802`.
The physical channel is independent, identical X/Z components of probabilities
1/1000 and 1/10000 respectively (Y from simultaneous independent components);
ideal syndrome extraction/maximum likelihood (ML) only, same 64 data and
1 logical, 63 stabilizers. No circuit-level overhead or physical threshold.

Each block is (length, number of physical sites transformed by H). Site
permutations within a block do not affect this iid channel; canonical first-h
orientation is sufficient. H swaps physical X and Z components, retaining
independence. Inner repetition ML compares complementary patterns with exact
integer likelihoods, grouped by the two site types. Outer parity probabilities
are (1 - (1-2pZ)^(m-h)*(1-2pX)^h)/2. Outer repetition ML compares complementary
parity assignments using exact integers grouped by block type. Inner wrong-block
decisions compose by parity; outer/inner logical errors independent, so total
failure is fx+fz-fx*fz. Cat-state convention matches the existing CodeSector.

## Negative discovery result

70 fixed-seed steepest-descent restarts, varying 3–12 blocks, moving sites between
blocks and changing local orientation, screened 79,696 distinct unordered
layouts. Exact rational recomputation of 64 finalists and restart terminals
keeps the previous [9,9,9,9,9,9,10] (all unrotated) as winner:
2.516781252640176e-11 any logical failure. The best sampled mixed orientation is
one H inside the length-10 block, 3.8086647355847953e-11 (51.3% worse).
Do not promote.

For the fixed incumbent block lengths a stronger proof excludes **every** nonzero
H orientation. A single rotated site in length-9 or length-10 block gives outer
failure 3.8045895173760716e-11 or 3.732053065802806e-11 respectively, already
larger than the incumbent *total* failure. Additional H only increases outer
parity crossover probabilities (all <1/2), equivalent to cascading a noisier
BSC observation. ML Bayes risk cannot decrease under stochastic degradation of
any observation. The outer risk is itself a lower bound on failure of either
logical component. Thus no fixed-layout local-H rotation can win, regardless
of the inner improvement. Two-block layouts have outer ML risk min(q1,q2)
at least q(length 2, no H), also above incumbent. At ≥13 blocks a block has
length≤4; its inner BSC ML failure is at least that of length 4 with all sites
low rate (all H), about 3e-8. This follows from adding observations and lowering
crossover being non-worsening. Parity of independent inner wrong decisions has
risk at least the largest component risk as all risks are ≤1/2. Such layouts
cannot beat the incumbent. This does **not** prove global optimality over every
length distribution with 3–12 blocks, other stabilizers, or other noise.

## Virtual validation

The actual CodeSector virtual backend is subclassed only to change frame
rotation and implement heterogeneous exact ML. Physical Hadamards swap X/Z
masks; the sign from simultaneous XZ must be retained. Actual 64-site MPS
materialization uses existing analytic cores and applies the local H. For both
incumbent and best mixed comparator, all 192 single-site X/Y/Z errors and 16
seeded weight-two errors are recovered on one arbitrary non-Clifford logical
state in the CodeSector. In 19 selected cases per layout, independent physical
MPS injection, 63 check expectation measurements, and physical recovery verify
the virtual frame and logical recovery. The undetected logical control changes
the state with syndrome zero. Maximum bond 4. No Monte Carlo claim about rare
failure; the rational likelihood calculation establishes the model result.
This virtual validation uses abstract ideal recovery and does not model noisy
gates, ancillas, or hardware, nor arbitrary high-entanglement computation.

## Reproduce

From this directory with AXIOM-GTC source at the pinned head:

```bash
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest -v test_local_axis_qec
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python local_axis_qec.py
```

Use `--reuse-search` only to rerun virtual validation on the retained search
receipt (does not reproduce the search). The receipt records source digest,
exact finalist ratios, certificate and validation. No stage/default changes.
