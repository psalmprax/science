# Frozen cyclic CSS code-capacity benchmark v1

**Research reference only.** This fixes the already-observed candidate in [QEC64_CYCLIC_DISCOVERY.md](QEC64_CYCLIC_DISCOVERY.md) at APEDP draft PR #103 commit `b26f364fdae2279a83d8b19e87948097464aaeb1`, tree `8cc7e7a97af2849c41ecef3ed2130d3d224c7441`. It is a retrospective freeze of bounded development evidence, not a pre-registered blind result, a deployed decoder, or a hardware threshold.

The [machine-readable manifest](qec64-cyclic-benchmark-v1.json), SHA-256 `23232821192d6405a16d8ea8d732e1f35bd362d27af7e306422e901d20d55698`, fixes all stabilizer masks and logical witnesses, both cyclic-root certificates, all 62 selector scores, exact rational endpoints, five fixed channels, the unequal-block comparator and 11 source/receipt hashes. It also pins the optional actual GTC sparse route at commit `8dcb69a1fd7c0d35864100a0e993a2fcbd786802`, including four source hashes. Timings are not admission criteria; no previously frozen benchmark is altered.

## Fixed benchmark

| Measure | Prior unequal-block incumbent | Cyclic CSS reference |
|---|---:|---:|
| Allocated data coordinates | 64 | 64 |
| Active / fixed spectator | 64 / 0 | 63 / 1 |
| Logical qubits | 1 | 1 |
| X / Z component distance | 9 / 7 | >=15 / >=8 |
| Ideal-syndrome failure (pX=.001, pZ=.0001) | 2.516781252640176e-11 | [1.012090714298322e-11, 1.019454479508523e-11] |

The selected generator polynomials are X `0xf69ac20921`, Z `0x88751` over GF(64), primitive polynomial x^6+x+1, consecutive root runs 1..14 and 0..6. There are 19 independent X checks and 44 independent Z checks including the |0> spectator. The logical X mask is `3031245406183`, logical Z mask `2235716`, selector **7** of two 31-character quotient portfolios. The manifest contains all masks, including the spectator Z check at bit 63 and the independent X/Z anticommutation witness.

The bound uses exact 637,393 weight-0-through-4 Z patterns (1, 63, 1,953, 39,711, 595,665). The exact omitted weight>=5 Z mass is charged against the achievable upper bound. Distance dX>=15 guarantees correction through weight seven; the entire X tail weight>=8 is charged conservatively. Independent components combine upper bounds as uZ+uX-uZ*uX. The lower bound is the truncated Z mass alone. Spectator X is detected and corrected ideally, spectator Z harmless. This is code capacity under perfect syndrome, not syndrome extraction performance.

The exact target comparison gives at least **2.4687529489825883×** lower failure (59.5% conservative reduction). All five declared channels favor the same fixed cyclic code versus the prior incumbent; the exact endpoints are in the manifest, not rounded thresholds.

## Opt-in replay and controls

From this directory with NumPy installed:

```sh
python replay_qec64_cyclic_benchmark.py
python -m unittest test_qec64_cyclic_benchmark -v
```

The independent replay checks evidence hashes before computation. It verifies the GF(64) primitive element and generator root sets by direct evaluation, independently recomputes rank, duals, quotient structure, commuting checks, spectator and logical witnesses, screens all 62 selector scores, and re-enumerates the selected Z syndrome/logical-class masses via a separate dictionary oracle. It checks every rational endpoint of the five channels, the exact X tail, and the previous 64-coordinate unequal-block comparator via direct complementary parity pairs. Hash, witness, spectator, root, invalid probability and overlapping-interval controls must reject.

Optional full verification of the **original virtual evidence** uses the actual pinned GTC source checkout; it does not rerun or overwrite the research receipts:

```sh
OPENBLAS_NUM_THREADS=1 python replay_qec64_cyclic_benchmark.py --gtc /path/to/axiom-gtc
```

The checkout must be at the exact pinned commit with a clean source subtree and pinned source hashes; run normal Python (not -O). This materializes each exact Clifford basis branch in the GTC SparseQuantum backend (524,288 Gaussian-integer amplitudes at exact mass one), applies the exact physical logical witnesses, checks 40 deterministic correctable Pauli frame samples, and compares 256 abstract H/T logical steps. It never materializes the full arbitrary 1,048,576-entry superposition because that exceeds the existing 1,000,000 support cap. Two complex logical amplitudes plus a Pauli frame are used for that compact route. This is not a compiled physical encoder or unrestricted 64-logical-qubit gate simulation.

## Future matched comparison

Use this new cyclic candidate as the fixed research incumbent, not the weaker unequal-block code. Same budget: allocate 64 data coordinates including any spectators; encode exactly one logical; document active and spectator coordinates. The ideal-syndrome and IID independent physical X/Z assumptions and all five rational channels must be matched. Use one fixed candidate across them. At target pX=1/1000 and pZ=1/10000, admit a *strict improvement* only if the independent candidate total failure **upper** bound is below the frozen cyclic benchmark's exact **lower** bound. Report the other four channels without reselection; claim panel-wide superiority only if this strict comparison also passes every channel. Overlapping intervals are inconclusive. Require full-rank commuting stabilizers and independent exact logical and distance evidence. Do not compare simulated wall time or hardware overhead in this ideal code-capacity benchmark. If a distinct channel, budget, or decoder contract is wanted, freeze a new separately labeled benchmark version rather than replacing these bytes.

No real noisy syndrome extraction, hardware timing/connectivity, leakage, correlated/heterogeneous channel, physical recovery or decoder latency is represented. Circuit-level performance may be worse for this denser algebraic code. No new code-family novelty, hardware threshold, official competition result, production default or governance change is asserted.
