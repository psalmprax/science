# QEC equation and benchmark comparison ledger

**Research record, 26 December 2026.** This ledger documents the three matched 64-data/one-logical equations, the separate earlier 15-data/three-logical extraction code, and the latest heterogeneous weighted two-fault decoder and physical recovery results. The source checkpoint is APEDP draft PR #103 `aab065c2b8dfabc96e9dd1ca5919216f588310af` (tree `0d87ccbc315a51d8ea75773c8a856bbef3fa19d1`). Prior frozen benchmarks, defaults and governance are not changed.

## 1. Notation and three actual matched equations

For a length-n binary mask m, define

```text
X(m) = product of X_j over set bits j of m
Z(m) = product of Z_j over set bits j of m
P(x,z) = X(x) Z(z) up to global phase
X(x) Z(z) = (-1)^(x·z) Z(z) X(x)
x·z = popcount(x & z) mod 2.
```

All coordinates are zero-based, and integer bit j represents coordinate j. A commuting stabilizer space of rank r on n data coordinates encodes k=n-r logical qubits. X-type and Z-type stabilizers must be orthogonal over GF(2). A pair of logical witnesses commutes with every stabilizer but anticommutes with one another, and neither is in the stabilizer group. This is a fixed algebraic quantum error-correcting code, not an ordinary regression equation.

### A. Textbook-style balanced Shor/repetition reference — eight 8-coordinate blocks

This is a **generalized Shor-type balanced 8×8 comparison construction**, not Shor's original nine-qubit code and not a universal baseline against every textbook or published QEC family.

For block lengths m=(m_0,...,m_{r-1}), let b_i=sum of earlier block lengths, B_i={b_i,...,b_i+m_i-1}, and M_i=sum_{j∈B_i} 2^j. The two concatenated cat basis states are

```text
|0_L> = tensor_i (|0>^m_i + |1>^m_i)/sqrt(2)
|1_L> = tensor_i (|0>^m_i - |1>^m_i)/sqrt(2)

S_Z = { Z_j Z_{j+1} : adjacent positions within each B_i }
S_X = { X(M_i XOR M_{i+1}) : i=0,...,r-2 }.
```

These equations define every physical check exactly: in this reference m=(8,8,8,8,8,8,8,8), b=(0,8,16,24,32,40,48,56). Thus 56 Z checks +7 X checks =63 independent generators on 64 data coordinates. A physical X-type logical witness is X(M_0), mask 255; a physical Z-type witness is one Z on each block's first coordinate, mask 72340172838076673. In the chosen cat-state basis the physical X-type witness is abstract logical Z, and physical Z-type witness is abstract logical X; do not confuse physical Pauli type with abstract logical action. Independent X/Z component distances are 8 and 8.

### B. Prior unequal-block equation — six 9-coordinate blocks plus one 10

The second equation retains exactly the same (S_X,S_Z,|0_L\rangle,|1_L\rangle) rules but selects

```text
m = (9,9,9,9,9,9,10)
b = (0,9,18,27,36,45,54)
```

There are 57 Z checks +6 X checks =63, still 64 data/one logical. The physical X-type logical witness is X(M_0), mask 511, and physical Z-type witness has mask 18049651735527937. The distances for physical X/Z errors are 9/7. This selected design trades some minimum distance for protection against the more frequent physical X component of the chosen biased noise model. It was the best of 1,538 exact-scored candidates in the bounded nondecreasing partition/orientation family, not the global optimum over all quantum codes. It loses to the balanced reference at equal and reversed bias; see [QEC64_VIRTUAL_DISCOVERY.md](QEC64_VIRTUAL_DISCOVERY.md).

### C. Current cyclic CSS equation — 63 active coordinates and one fixed spectator

Use the binary cyclic length-63 polynomial ring GF(2)[z]/(z^63−1). Construct generator root factors over GF(64) using primitive polynomial t^6+t+1; the primitive element has order 63. The exact generator polynomials are

```text
g_X(z) = 1+z^5+z^8+z^11+z^17+z^22+z^23+z^25+z^27+z^28
         +z^31+z^33+z^34+z^36+z^37+z^38+z^39 = 0xf69ac20921
g_Z(z) = 1+z^4+z^6+z^8+z^9+z^10+z^15+z^19 = 0x88751
C_X = <g_X>, C_Z = <g_Z>
S_X = C_Z^perp, S_Z^0 = C_X^perp
```

These are classical word-code generator polynomials, not the individual quantum stabilizer masks. The X code has consecutive roots 1..14, the Z code 0..6. The Vandermonde consecutive-root argument proves distance lower bounds 15 and 8: a nonzero word of smaller weight would give an invertible linear system on its distinct nonzero support elements with zero output. The dual stabilizers initially commute and encode five logical qubits. Enumerate 31 nonzero characters of the five-dimensional logical quotient for each of two cyclic constructions (62 choices total). Choose selector 7 (binary 00111), and let (l_X) be the XOR of its first three ordered quotient representatives. Add four independent Z logical checks in the kernel of pairing with (l_X), then add a separate Z check on spectator coordinate 63. The complete exact chosen masks and witness pair are below.

The final code has 19 independent X checks and 44 independent Z checks including the |0> spectator. It encodes one logical qubit in 64 allocated data coordinates; rank 63. The active CSS logical vectors have

```text
|0_L> = 2^(-19/2) sum_{s in S_X} |s,0>
|1_L> = X(l_X)|0_L>
alpha|0_L> + beta|1_L>, |alpha|^2+|beta|^2=1.
```

Here the physically X-type witness (l_X=3031245406183) realizes abstract logical X and the physically Z-type witness (l_Z=2235716) realizes abstract logical Z in this basis. The spectator is included in the allocated budget; its X component is detected/corrected ideally and its Z component harmless. Exact virtual execution materializes each Clifford branch of 524,288 Gaussian-integer amplitudes at mass one; the full arbitrary 1,048,576-entry superposition exceeds the existing sparse cap. The compact route retains two complex logical amplitudes plus Pauli frame; it is not unrestricted 64-logical-qubit simulation. See [QEC64_CYCLIC_DISCOVERY.md](QEC64_CYCLIC_DISCOVERY.md) and its frozen benchmark.

## 2. Exact error-probability equations and matched comparison

The first two constructions have ideal, perfect stabilizer syndrome and independent IID physical X/Z site components with pX=1/1000, pZ=1/10000. For a block of length m, define exact binomial predicates

```text
r_m(pX) = sum_{j>m/2} C(m,j) pX^j(1-pX)^(m-j)
        + (1/2) C(m,m/2) pX^(m/2)(1-pX)^(m/2) if m is even
q_m(pZ) = [1-(1-2pZ)^m]/2
F_Z = [1-product_i (1-2 r_{m_i})]/2
P(b) = product_i q_{m_i}^{b_i}(1-q_{m_i})^{1-b_i}
F_X = sum_{one representative of each complementary pair b,1-b}
      min(P(b),P(1-b))
F_any = F_X+F_Z-F_X F_Z.
```

The inner majority-vote tie contributes half its mass. Outer parity recovery chooses the more probable of two complementary strings, so the smaller mass is its exact ML failure. Their independent union is the matched any-logical-error score, not a simulator timing score.

For the cyclic CSS code, enumerate all Z-error site subsets E of weight 0..4, and set (s(E)=H_X E) and (b(E)=l_X\cdot E). Integer-weight exact coset masses (probability, not sample counts) give

```text
M[s,b] = sum_{E: |E|<=4, s(E)=s, b(E)=b} pZ^|E|(1-pZ)^(63-|E|)
L_Z = sum_s min(M[s,0], M[s,1])
T_Z = sum_{w=5}^{63} C(63,w) pZ^w(1-pZ)^(63-w)
U_Z = L_Z + T_Z
T_X = sum_{w=8}^{63} C(63,w) pX^w(1-pX)^(63-w)
L_total = L_Z
U_total = U_Z + T_X - U_Z T_X.
```

The 637,393 weight-0-through-4 patterns (1,63,1,953,39,711,595,665) are exhaustively counted. The truncated optimum is a lower bound; the omitted Z and X tails upper-bound an achievable fixed decoder's error. Distances prove all X errors of weight ≤7 are correctable, not that every larger error fails. Exact reduced Fractions are in [qec64-cyclic-benchmark-v1.json](qec64-cyclic-benchmark-v1.json); the displayed conservative ratio is computed from the **exact prior score divided by exact cyclic upper bound**, rather than rounded decimals. The 64/1 scores have the same data/logical budget and target channel. The virtual simulator and real noisy extraction are separate tests.

## 3. Earlier [[15,3,5]] extraction code: do not compare unlike resources

The earlier higher-order code is a general non-CSS Pauli stabilizer, with a packed 30-bit row (r=x|(z<<15)) defining (P(x,z)) on 15 data coordinates. The original chosen and lower-Y degree-7 bases are both included below; their 4,096-element commuting stabilizer subgroup is identical. A verified weight-five logical witness is outside this subgroup and commutes with it; the prior independent enumeration excluded all lower-weight logicals. It encodes **three** logical qubits and uses 12 check ancillas (27 allocated physical), not 64 data/one logical. Its separately verified ideal code-capacity any-logical-failure interval and two-round circuit results must not be used to calculate the above 64/1 ratio. See [HIGHER_ORDER.md](HIGHER_ORDER.md), [ELEMENTARY_TEMPORAL.md](ELEMENTARY_TEMPORAL.md) and [QEC_EXTRACTION_BENCHMARK_V1.md](QEC_EXTRACTION_BENCHMARK_V1.md). Exact earlier two-round elementary-location results are appended for context; they grant a distinct perfect-terminal mode, not a hidden syndrome in observed-only recovery.

## 4. Current circuit equation, indexed weighted decoder and recovery

The 64/1 noisy extraction circuit actually allocates 64 data coordinates and 63 prepared syndrome ancillas = 127 physical coordinates. X-check ancillas are prepared |+>, apply CNOT ancilla→data and read X; Z-check ancillas are prepared |0>, apply CNOT data→ancilla and read Z. The cyclic combined parity-zero schedule uses 15 disjoint CNOT layers + prep/read per round. The comparable combined incumbent uses 19 layers. Independent conjugation of all 254 Pauli basis generators verifies exact ideal Clifford equivalence against separated ordering. Count every active idle site; unprepared/reset ancilla is inactive. The default frozen noisy extraction result uses identical independent event rate p=1e-7 or 1e-8, direct prep/readout flips, CNOT uniform nonidentity two-site Pauli, idle uniform X/Y/Z. See [QEC64_NOISY_BENCHMARK_V1.md](QEC64_NOISY_BENCHMARK_V1.md).

For a full observed three-round history s (189 bits), target t is the final 65-bit coset (63 residual syndrome bits plus two logical-character bits). The current weighted decoder replaces uniform-location weights with exact event odds. Let event i occur independently with p_i, outcome a uniform among k_i allowed Pauli signatures (s_{ia},t_{ia}), and let o_i=p_i/(1-p_i). Choose a common integer denominator D for the normalized single-outcome odds w_{ia}=o_i/k_i, so u_{ia}=D w_{ia} is integer. The exact indexed convolution excludes two outcomes of the same event location:

```text
A[s,t] = sum_{i,a} u_ia * 1[(s_ia,t_ia)=(s,t)]
B[s,t] = sum_i sum_{a,b} u_ia u_ib
         * 1[(s_ia XOR s_ib,t_ia XOR t_ib)=(s,t)]
D2[s,t] = (sum_{v,w} A[v,w] A[s XOR v,t XOR w] - B[s,t])/2
W[s,t] = D^2 * 1[s=0,t=0] + D A[s,t] + D2[s,t]
t_MAP(s) = argmax_t W[s,t] (smallest packed t breaks a tie)

P0 = product_i (1-p_i)
P1 = P0 sum_i o_i
P2 = P0 sum_{i<j} o_i o_j
P(>=3) = 1-P0-P1-P2.
```

All <=2 per-observation posterior weights share the omitted positive factor P0/D². Distinct-event XOR permits overlapping physical Pauli impacts but excludes impossible reuse of the same underlying event. No quadratic full pair table is stored. Heterogeneous profiles scale independent event probabilities by rate; the synthetic adjacent idle XX/ZZ pair shock is an independent underlying event, not calibrated device crosstalk. Weighted conditional exactly-two held-out pairs are drawn from odds-product probabilities (reject the whole pair on equal location). Three real noisy rounds give the observed-only task; perfect-terminal grants a separate uncosted ideal syndrome. Destructive noisy logical X/Z readout adds 64 site readout flips and measures only a single logical basis bit; it is not preservation of arbitrary unknown logical state. Details and complete receipts in [QEC64_WEIGHTED_MULTIFAULT.md](QEC64_WEIGHTED_MULTIFAULT.md).

For the old one-fault exact protocol, F failing integer single-location units in denominator 15, with L locations, yields

```text
L_failure = (F/15) p(1-p)^(L-1)
U_failure = L_failure + 1-(1-p)^L-Lp(1-p)^(L-1).
```

For heterogeneous weights, replay exact zero/one posterior contributions and use their respective exact lower/upper risk plus total omitted higher-event probability. The sampled exactly-two conditional failure estimate is not an exhaustive unconditional error rate. At higher base p=1e-5, only the weighted uniform profile retains a strict rigorous overall advantage; the other three rigorous intervals overlap despite favorable conditional sample counts. Perfect-terminal and destructive readout zero-sample results also tie stronger incumbents, not a superiority certificate.

### Physical recovery equation

Construct a binary right inverse of the commutation map C: physical X/Z masks → 65-bit data coset. Solve (C(r)=t_{MAP}(s)), with one physical X/Y/Z gate per nonzero data site; Y is both bits, up to global phase. A correction chosen as r leaves residual coset (t\oplus C(r)); recovery output fault Pauli f adds (C(f)). The circuit-witness lift retains the old exact weight<=2 data lookup and Gaussian solve, then considers actual independently validated single-circuit physical residual witnesses and XOR of two retained witness representatives, and strictly weight-decreasing stabilizer reductions. Since the old solution is retained, no recovery-mask weight can worsen on an admitted comparison. This is a bounded search, not proof of global minimum recovery weight.

For w actual physical correction gates, independent post-gate recovery error p_R with uniform XYZ gives

```text
Pr(no recovery fault) = (1-p_R)^w
Pr(each specific one-gate Pauli fault) = p_R(1-p_R)^(w-1)/3
Pr(>=2 recovery faults) = 1-(1-p_R)^w-wp_R(1-p_R)^(w-1).
```

Evaluate the actual residual coset for each no/single-gate error. The previously measured full uniform joint protocol and the latest weighted joint sample are different experiments. At p=1e-5 and p_R=20p, the uniform indexed/recovery cyclic full-protocol rigorous interval is [0.003886491686,0.004906717804] versus strongest tested incumbent lower 0.006382204098 (about 23.12% lower conservatively; all 12 tested p×ratio comparisons favorable). It uses heavier correction masks: mean 6.1185 on exactly-two uniform extraction cases versus ascending incumbent 1.8975. The later circuit-witness optimized lift cuts this same sample's intended correction cost 6.1185→2.454 gates, maximum 31→19, mean reduction 59.89%, without changing the 354 decoder failures. The modest estimated gated risk difference is not a general statistically demonstrated overall failure reduction. The earlier uniform joint [receipt](qec64-joint-recovery.json), optimized [receipt](qec64-joint-witness.json) and weighted joint [receipt](qec64-weighted-joint-recovery.json) preserve their differing assumptions and actual results.

## 5. Verified numeric and mask register

The following register is generated by [verify_qec_equation_ledger.py](verify_qec_equation_ledger.py). It independently evaluates the two polynomial root certificates, selected full stabilizer rank/commutation/logical witnesses, exact selected low-weight Z masses, X tail and complementary-pair rectangular scores. It checks equivalent earlier 15/3 stabilizer subgroups and the explicit weight-five witness. The observed sample tables and source-hash register are projected unchanged from pinned receipts. Displayed decimal values are rounded; exact fractions determine strict comparison direction.

<!-- BEGIN CHECKED REGISTER -->
### Exact matched 64-data/one-logical scores, pX=1/1000, pZ=1/10000

| Construction | X/Z distance | Any logical failure |
|---|---:|---:|
| Balanced 8×8 | 8/8 | 2.93597066428e-10 (exact) |
| Unequal 9,9,9,9,9,9,10 | 9/7 | 2.51678125264e-11 (exact) |
| Selected cyclic | >=15/>=8 | [1.0120907143e-11, 1.01945447951e-11] |

- Balanced/unequal = 11.665577456137× exactly derived.
- Unequal/cyclic conservative minimum ratio ≈ 2.468752948983×.
- Balanced/cyclic conservative minimum ratio ≈ 28.799428746422×; minimum reduction ≈ 96.527708904211%.
- Physical X/Z witness masks for balanced: 255, 72340172838076673; unequal: 511, 18049651735527937.

### Complete selected cyclic basis (decimal bit masks)

```text
X (19 rows):
19019971411729, 38039942823458, 76079885646916, 152159771293832, 287567464910337, 575134929820674, 1134036668024597, 2268073336049194, 4517711240078149, 9016988927064475, 18014960164686887, 36029920329373774, 72059840658747548, 144119681317495096, 288239362634990192, 576461941051636721, 1152923882103273442, 2305847764206546884, 4611695528413093768
Z (44 rows, last is spectator):
17392595, 34785190, 69570380, 139140760, 278281520, 539302323, 1078604646, 2157209292, 4297174603, 8594349206, 17188698412, 34360005003, 68720010006, 137440020012, 274880040024, 549760080048, 1099520160096, 2199024107795, 4398048215590, 8796096431180, 17592192862360, 35184385724720, 70368755270067, 140737494376629, 281474988753258, 562949960163591, 1125899920327182, 2251799823312847, 4503599630298189, 9007199260596378, 18014398521192756, 36028797026042299, 72057594052084598, 144115188088005951, 288230376159816109, 576460752319632218, 1152921504622036327, 2305843009226729757, 4611686018436084201, 558929, 1117858, 6694860, 11167828, 9223372036854775808
logical X = 3031245406183; logical Z = 2235716
five quotient X masks = 1059158362401, 2118316724802, 4236633449604, 8473266899208, 16946533798416
selector (binary) = 00111
gX exponents = 0, 5, 8, 11, 17, 22, 23, 25, 27, 28, 31, 33, 34, 36, 37, 38, 39
gZ exponents = 0, 4, 6, 8, 9, 10, 15, 19
```

### Separate [[15,3,5]] extraction code

```text
Original basis packed X|(Z<<15):
21759873, 42278208, 76288409, 286589038, 369899530, 437195798, 552734752, 592593280, 612418323, 621357571, 859997829, 945832164
Frozen degree-7 basis packed X|(Z<<15):
11993664, 39124999, 42278208, 76288409, 118788640, 135716904, 342638672, 552734752, 576782484, 592593280, 671192338, 774378048
Independent weight-five logical witness = 8749316; Pauli string = ZZXZIIIIYIIIIII
```

| Two rounds at p=1e-5 | Old | Frozen degree-7 |
|---|---:|---:|
| Elementary gates/round | 154 | 126 |
| Active locations | 413 | 357 |
| Observed-only full recovery | [0.00075379555251, 0.000753807172413] | [0.000696288469955, 0.000696295969629] |
| Perfect-terminal logical | [3.63533904625e-08, 4.79732937979e-08] | [2.48511766568e-08, 3.23508502547e-08] |

### Weighted decoder: 1,000 conditional exactly-two underlying-event samples per cell

| Profile | Base p | Cyclic old→new | Best tested incumbent new | Rigorous strict cyclic win? |
|---|---:|---:|---:|---|
| uniform | 1e-07 | 876→177 | 245 | Yes |
| uniform | 1e-05 | 876→177 | 245 | Yes |
| gate_readout_dominated | 1e-07 | 755→118 | 160 | Yes |
| gate_readout_dominated | 1e-05 | 760→118 | 166 | No, overlap |
| idle_dominated | 1e-07 | 852→168 | 205 | Yes |
| idle_dominated | 1e-05 | 866→172 | 237 | No, overlap |
| correlated_idle_pairs | 1e-07 | 779→119 | 184 | Yes |
| correlated_idle_pairs | 1e-05 | 764→121 | 160 | No, overlap |

### Circuit layer and active-location resource comparison

| Arm | Ticks (3 rounds) | Active locations | CNOT support/round |
|---|---:|---:|---:|
| cyclic | 174 | 13971 | 882 |
| incumbent | 75 | 5193 | 223 |
| cyclic_min_support_greedy | 114 | 8997 | 630 |
| cyclic_min_support_balanced | 81 | 5583 | 630 |
| incumbent_interleaved | 75 | 5193 | 223 |
| cyclic_combined | 51 | 4587 | 630 |
| incumbent_combined | 63 | 7332 | 223 |

### Weighted joint extraction+recovery sample, p=1e-5 and pR=5p

| Profile | Cyclic sample interval | Best incumbent sample lower | Cyclic intended gates (mean) |
|---|---:|---:|---:|
| uniform | [0.177288127145, 0.177288262667] | 0.245076888622 | 6.575 |
| gate_readout_dominated | [0.118274986291, 0.118275116553] | 0.166044141423 | 6.122 |
| idle_dominated | [0.172195477826, 0.172195550839] | 0.237072810028 | 4.422 |
| correlated_idle_pairs | [0.121280410704, 0.121280544283] | 0.160063816967 | 6.165 |

### Actual recovery witness optimization (same 2,000 extraction pairs)

- Intended gates mean: 6.1185 → 2.454; maximum 31 → 19; strictly improved frames 603; same indexed-decoder failures 354.
- pR=5e-5 prior sample interval [0.177275208713, 0.177275330511], new interval [0.177109404454, 0.17710941508].

### Pinned source receipt and implementation hashes (SHA-256)

- [qec64-rectangular.json](qec64-rectangular.json): `d4658821881e952a9d517cc7352b4ec524cb09ef9713f2b9dba297db8def536d`
- [qec64-cyclic-css.json](qec64-cyclic-css.json): `398a323b6ac9404e6af70692c8f6fa3b2f37417261d0157cbe19c57aadb684e4`
- [qec64-cyclic-benchmark-v1.json](qec64-cyclic-benchmark-v1.json): `23232821192d6405a16d8ea8d732e1f35bd362d27af7e306422e901d20d55698`
- [higher-order-independent.json](higher-order-independent.json): `f2fcccddbd93ac1385d542aa94a23d580abce41fe1915efcea7d62c4158d1743`
- [qec-extraction-benchmark-v1.json](qec-extraction-benchmark-v1.json): `c2323656d28516258de70fd4ce333f62ee65e1564ce13c1b2a25a483698eb05f`
- [qec64-noisy-extraction-final.json](qec64-noisy-extraction-final.json): `271863c7981b5d5ddf353101a68444fb00d87636fb9ca10bcad46a9ea7ea6274`
- [qec64-noisy-benchmark-v1.json](qec64-noisy-benchmark-v1.json): `c30ef66a8a20f7f6a4b4a274be14126946b1dddb09e436083ee1ce37f2b6fa78`
- [qec64-multifault.json](qec64-multifault.json): `6679d7bc18281ca1b5a331adb3ac5ef2d3ef69f7c194bdd66cca376624535f57`
- [qec64-joint-recovery.json](qec64-joint-recovery.json): `01f39009ad4eec56669e5a6b7aa2e9079cd9ff2e06c779028c522cf0a5fdfac3`
- [qec64-witness-recovery.json](qec64-witness-recovery.json): `485198f52d3674de882e7f0200a7812f16b4028b6f9b0c040ec3abe9ac26e998`
- [qec64-joint-witness.json](qec64-joint-witness.json): `dbd77da9b640f456f82eec22986977e4cbe9b3c7ae2a60430218d59a792d1398`
- [qec64-weighted-multifault.json](qec64-weighted-multifault.json): `7abd3dc55a238804c9e00a8bd8d18905a966e8066df245398b2ca51aaa687838`
- [qec64-weighted-joint-recovery.json](qec64-weighted-joint-recovery.json): `7be0ae685f0b65644a3eec0c3b371a8a4b85dca1e99f05b25a275a895508a472`
- [qec64-weighted-readout.json](qec64-weighted-readout.json): `c5e6d9ceef4363a0183851a5e812559d7ea0ed9b415ad50ae1db91ff0a231f78`
- [qec64_weighted_multifault.py](qec64_weighted_multifault.py): `32e03e5a45dc0f0feac00efb09bdb8c7b099db850137227eb63b6dd42706340f`
- [qec64_recovery_lift.py](qec64_recovery_lift.py): `7bc4b096390e92d2045c0f26f82955739307b967ef049e17f5deef9e3de14a4f`
- [qec64_witness_recovery.py](qec64_witness_recovery.py): `448313ca3ae42804f068d10d7b3c7683853f8a008ac9e501dbbea7c91079eaef`
<!-- END CHECKED REGISTER -->

## 6. Reproduction and limits

From this directory:

```sh
python verify_qec_equation_ledger.py
python -m unittest test_qec_equation_ledger test_qec64_weighted_multifault -v
```

For full independent benchmark replay use the existing frozen scripts `replay_qec64_cyclic_benchmark.py`, `replay_qec64_noisy_benchmark.py`, and `replay_qec_extraction_benchmark.py`. The current weighted and circuit-witness results are documented in [QEC64_WEIGHTED_MULTIFAULT.md](QEC64_WEIGHTED_MULTIFAULT.md), [QEC64_JOINT_RECOVERY.md](QEC64_JOINT_RECOVERY.md), and [QEC64_WITNESS_RECOVERY.md](QEC64_WITNESS_RECOVERY.md). No benchmark is rewritten.

These are modeled code-capacity and noisy extraction results plus actual compact/sparse virtual simulation and physical Pauli command masks. They do not prove a real hardware threshold, arbitrary logical gate fault tolerance, general quantum advantage, superiority over all known QEC families, or full higher-order decoding. Larger active-event counts, calibrated correlated/heterogeneous physical channels, leakage, routing, native recovery/measurement noise and latency, noisy long-run memory, and independent physical experiments remain separate research gates.
