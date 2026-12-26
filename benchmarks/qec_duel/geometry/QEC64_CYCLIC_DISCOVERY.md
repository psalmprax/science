# Further 64-qubit QEC discovery: cyclic CSS code and logical-quotient reduction

Research-only. This follows the frozen 64-data/one-logical unequal-block reference in [QEC64_VIRTUAL_DISCOVERY.md](QEC64_VIRTUAL_DISCOVERY.md) (APEDP `c81af34a702ba97c4336537f7873c98cae6c11cc`) and uses the code-sector representation strategy and actual exact sparse backend of AXIOM-GTC `8dcb69a1fd7c0d35864100a0e993a2fcbd786802`. The [simulator Benchmark V1](https://github.com/psalmprax/axiom-gtc/blob/6aadd95940ed0076015e7275ef1b95813777793a/docs/QEC64_CODE_SECTOR_FROZEN_BENCHMARK_V1.md) is frozen separately; no existing benchmark, threshold, default or production gate is modified.

## Search and certificates

The local-Hadamard extension of our existing block family first screened 79,696 distinct site-orientation configurations: [local-axis study](LOCAL_AXIS_QEC.md). No better candidate was admitted there, and every nonzero local H on the original block lengths is independently excluded under the target channel. We then changed code geometry rather than merely tuning the same repetition construction.

For two 63-coordinate binary cyclic CSS pairs, construct generator polynomials over GF(64) using arithmetic modulo x^6+x+1 with verified primitive element order 63. We multiply the binary cyclotomic closure's root factors, verify GF(2) coefficients and independently evaluate the consecutive roots. The distance consequence follows from a Vandermonde argument: a nonzero word of weight w within a consecutive run would give a nonsingular w×w Vandermonde system in its distinct nonzero support field elements, impossible for a word vanishing at all those roots. Thus a consecutive run of d-1 roots certifies classical distance at least d.

The selected pair has X-word roots including 1..14 and Z-word roots including 0..6. Exact GF(2) duals have ranks 39 and 19 and commute. The pair initially encodes five logical qubits. Enumerate all 31 nonzero dual logical-quotient characters for each code (62 complete choices). Fix four undesired logicals by adding four Z-type checks in the kernel of the chosen X logical witness. This preserves commutation and cannot reduce either proven distance. Exact rank and logical witness checks confirm one protected logical qubit. The 64th coordinate is a fixed |0> stabilizer, with its X component detected and corrected ideally and its Z component harmless: **63 active + 1 fixed spectator, 64 allocated data coordinates, one logical qubit**. The resulting total stabilizer rank is 63; the X- and Z-component distance lower bounds are 15 and 8. This is a bounded search of two cyclic constructions and quotient choices, not a proof of global optimality or a new code family.

## Matched-channel probability bounds

We enumerate **all 637,393 weight-0-through-weight-4 Z error patterns** (counts 1, 63, 1,953, 39,711, 595,665). Under the independent Z component rate, aggregate exact integer weights by complete syndrome and logical coset and sum the smaller mass in each binary logical class. This truncated MAP error lower bounds the full-channel optimum; adding the exact weight>=5 tail upper bounds an achievable truncated-table decoder (unseen mass conservatively charged as failure). An independent dictionary oracle repeats the complete low-weight enumeration using only the actual selected logical mask, not the five-character search or NumPy histogram. Any X error of weight <=7 is correctable because dX>=15; we conservatively charge the entire weight>=8 X probability as failure. The two physical components are independent and so combining their bounds gives a logical-failure interval. No full larger-weight deployed decoder is established.

| Same allocated data/one-logical budget | Unequal-block reference | Selected cyclic CSS |
|---|---:|---:|
| Coordinates | 64 active | 63 active + 1 fixed spectator |
| Logical qubits | 1 | 1 |
| X / Z component distance | 9 / 7 | **>=15 / >=8** |
| Ideal-syndrome failure, pX=.001 pZ=.0001 | 2.516781252640176e-11 | **[1.012090714298322e-11, 1.019454479508523e-11]** |

Even the upper bound is at least **2.46875× lower** than the reference (59.5% conservative reduction). Sensitivity bounds also favor the selected code in all five declared independent-data channels: at lower and higher 10:1 noise, at least 2.434× and 2.526×; equal bias, 2.253×; reverse bias, 2.253×. These are hypothetical ideal data channels, not a physical threshold or universal superiority result.

## Use of the new virtual simulator

The previous code-sector engine represents one protected logical amplitude pair and an exact Pauli frame. Extend that representation strategy from cat indices to the selected CSS affine binary subspace. The actual existing AXIOM-GTC SparseQuantum backend receives each analytically constructed **exact Clifford basis branch** on 64 coordinates (524,288 Gaussian-integer nonzero amplitudes, exact probability mass one); apply actual physical logical X and Z witness gates and verify support translation, signed phase, and return to the original branch. This is initialization from an independently checked algebraic support, not a compiled physical encoder.

The full combined arbitrary logical superposition would have 1,048,576 nonzero entries, exceeding the existing 1,000,000 sparse-support cap. It is not materialized. Keep two complex logical amplitudes with the frame, as in the optimized virtual route. On one arbitrary phase-bearing encoded state, 40 sampled weight-0..3 physical error cases match the independently probed affine-support syndrome signs, recover via unique low-weight lookup and canonicalize correctly. Undetectable logical X/Z controls alter state instead of being erased. Compare 256 abstract H/T logical steps to an independent two-amplitude reference; the numerical difference is zero. This uses actual GTC sparse output for the separate basis states and compact virtual computation for their superpositions, **not** unrestricted physical MPS or a non-Clifford physical gate implementation.

## Reproduce

From the geometry directory with AXIOM-GTC at the pinned source:

```sh
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python qec64_cyclic_css.py --out /tmp/qec64-cyclic-css.json
PYTHONPATH=/path/to/axiom-gtc/src OPENBLAS_NUM_THREADS=1 python -m unittest test_qec64_cyclic_css test_local_axis_qec -v
```

The [complete retained numerical receipt](qec64-cyclic-css.json) contains stabilizer masks, logical witnesses, exact rational endpoints, all quotient finalist scores, channel bounds and virtual validation. Hardware extraction ancillas/gates, connectivity, time, decoder latency, correlated errors, leakage and realistic noisy recovery are not modeled. A high-distance algebraic code may have much more costly extraction than the earlier structured code; no circuit-level superiority over the 15/3 or 64/1 frozen benchmarks is claimed.
