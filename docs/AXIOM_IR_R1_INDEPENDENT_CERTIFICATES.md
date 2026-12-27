# AXIOM-IR R1 independent regional validation

Prediction recorded before replay: exact independent finite-field and reversible
region certificates should agree with GTC, LOOP and SCIENTIA-X on their concrete
admitted candidates; deliberately corrupted inputs, gates, phase, scratch
lifetime and resource claims should be rejected. Fixed-lifetime R11 receipts
should *not* establish a global width of 889. Experiment by OpenAI Dot APEDP
worker, 2026-12-27; source branch
`research/consolidated-20261226` at
`07b3db603a3e179027085dfbaec36c25cf086886`.

## Independent checks

The APEDP verifier imports no proposer/compiler. It proves irreducibility,
invertibility of all basis maps and all bilinear basis pairs using polynomial
GF(2) arithmetic. It symbolically propagates Boolean ANFs on arbitrary input
and target variables; clean scratch starts at zero and dirty scratch at fresh
indeterminates, each allocation must be released restored, relative phase is
tracked exactly. Unsupported reset, measurement or gates and resource-bounded
symbolic expansion fail closed. No sampled correctness claim is substituted.

Inputs copied from the collaborating repositories are immutable receipt
snapshots under `benchmarks/quantum_compilation/axiom_ir_r1_inputs`; each
raw input SHA256 is recorded in the output.

| Concrete candidate | Independent result | Interface width | CX | CCX | CZ |
|---|---:|---:|---:|---:|---:|
| GTC GF4096 multiplication XOR | 144 exact basis pairs / unitary | 36 | 464 | 42 | 0 |
| GTC actual GF(2^24) multiplication XOR | 576 exact basis pairs / unitary | 72 | 2098 | 99 | 0 |
| SCIENTIA-X GF4096 projective alternative | 144 exact basis pairs / unitary | 36 | 449 | 42 | 0 |
| GTC GF4096 projected phase | exact scalar phase only | 24 | 46 | 0 | 12 |
| GTC actual GF(2^24) projected phase | exact scalar phase only | 48 | 350 | 0 | 24 |

Actual GF(2^24) input tensor equals the pinned R6 actual block tensor receipt.
SCIENTIA-X's candidate saves 15 CX against the strongest tested GTC R1
36-wire arm (same 42 CCX), not against an entire decoder. Phase-only gates may
not replace an arbitrary-target accumulator unless the consumer is separately
proved equivalent.

LOOP replay reproduced all 3 GF4096 arms (36/37/38 wires, 1,364/1,160/956
gates, unchanged 42 Toffoli-like gates). A separate fixed DAG region was
infeasible at 2 scratch slots (all 5 reachable states exhausted), while two
emitted circuits passed exact independent arbitrary-input/clean restoration
checks: 3 scratch/7 total wires/15 gates/6 CCX; 4 scratch/8 total
wires/13 gates/4 CCX. The dependency schedules were independently checked.
These are not global optimum claims for other DAGs, IRs or circuit libraries.

## Actual decoder limits

Reconciliation of R11 receipts (the raw decoder artifact is not checked out):
840 fixed + reported peak scratch 60 = 900 wires. A 889-wire target requires
49 scratch, an 11/60 or 18.33% scratch reduction. Matching hashes and operation
counts reconcile 510,127 reported R10 instructions removed and a further
40,594 clean identities, total 550,721; recorded regional CCX unchanged.
Even the reported optimistic fixed-lifetime screen retains 60 peak scratch
and 29,523,085 over-target operation steps. Neither 889 nor a new official
competition score is established; full binary replay, consumer proofs and
a rescheduled peak-reducing implementation are necessary. This document does
not inherit any externally verified score from those receipts.

## Replay

From repository root:

```sh
PYTHONPATH=. python tests/test_axiom_ir_certificate.py -v
PYTHONPATH=. python scripts/verify_axiom_ir_r1.py /tmp/ir-r1-certificate.json
cmp /tmp/ir-r1-certificate.json benchmarks/quantum_compilation/axiom_ir_r1_certificate.json
```

Local changes only; neither stage nor master merged. Hosted CI and trustee
requirements are unchanged.

## R1 continuation: explicit phase-consumer admission (fail closed)

A narrower phase region is not an arbitrary-target multiplication. The new
`axiom.ir.phase-consumer-admission/v1` contract requires a common interface,
complete reference consumer gate sequence, caller-pinned digest of that
sequence and interface, independently verified field phase artifact and its
digest, its exact ordered placement, and complete candidate prefix/suffix.
The verifier independently replays both sequences and compares every output
ANF and the entire signed phase polynomial. Explicit allocated clean scratch
must be restored and released; all arbitrary dirty states must be in the
common interface. Internal dirty borrow ordering and measurement/reset are
currently unsupported by this composition boundary and rejected. The result
certifies only the supplied region. A self-declared producer source hash is
not enough; the caller must pin it independently.

**Prediction:** constructed compute–Z–uncompute consumers using actual FF
block gates should admit scalar phase substitution when target-clean, but
preserving an arbitrary original target needs a separate phase correction.
The full arbitrary-target multiplication, without that consumer, must fail.
Experiment by OpenAI Dot APEDP worker, 2026-12-27.

| Constructed local consumer | Source → candidate width | Source → candidate CCX | Source → candidate CX | Candidate CZ |
|---|---:|---:|---:|---:|
| GF4096, clean target | 36 → 24 | 84 → 0 | 928 → 46 | 12 |
| GF4096, arbitrary target with Z correction | 36 → 36 | 84 → 0 | 928 → 46 | 12 |
| Actual GF24 tensor, clean target | 72 → 48 | 198 → 0 | 4196 → 350 | 24 |
| Actual GF24 tensor, arbitrary target with Z correction | 72 → 72 | 198 → 0 | 4196 → 350 | 24 |

The source contains one scalar-projection Z, retained as an explicit correction
in the arbitrary-target candidate. This is a verified **constructed**
consumer, not a consumer extracted from the actual decoder. Raw decoder,
original lifetime trace, and adjacent consumer gates are unavailable.

Existing LOOP R7 source audit (`docs/AXIOM_OMEGA_R7.md`) records 5,892 zero
probes on 283 blocks with no coordinate proven zero and no all-zero target
coordinate on three saved 64-shot packs. A historical projection screen
identified block 112466808–112471440 with both normalized halves consisting
of scratch registers, but R7 and R11 source lineage hashes differ and no
consumer equivalence or coordinate remapping is available. Scratch labels
alone cannot establish clean input. Do not admit this block or claim 889
global width until the complete actual consumer and its physical lifetimes
are pinned and independently replayed.

Replay:

```sh
PYTHONPATH=. python tests/test_axiom_ir_admission.py -v
PYTHONPATH=. python scripts/replay_axiom_ir_admission.py /tmp/ir-r1-phase-admission.json
cmp /tmp/ir-r1-phase-admission.json benchmarks/quantum_compilation/axiom_ir_r1_phase_admission.json
```

All ten test methods pass, including the constructed controls and rejection
of missing reference, unauthorized digest, changed phase artifact, overlapping
placement, uncompensated dirty target, phase-only substitution for full
multiplication, missing correction, internal dirty borrow and measurement.

## External public baseline recovery (APEDP independent 2026-12-27)

The official reference verifier is already tracked in this checkout at
`apedp_dyn/sandbox/google-verifiable-quantum-circuit-compilation/verifiers/dqi/verify_submission_dqi.py`
with SHA-256 `f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65`,
matching previous historical receipts. Its reference source and Apache
license are also tracked. New access to the competition data listing
without authentication returned HTTP 401; no login, terms acceptance,
submission, or score upload occurred.

A separate public corpus was accessible without authentication:
[public corpus](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits).
The manifest contains 1,144 rows (216 DQI); the exact R11 internal source
`89c87e70e977f90065561ca4fa2fd68ba0e454b5c1bb81bc04c38a62c9da7177`
is absent. The manifest's mere license label is insufficient: for example,
the [EigenOS NOTICE](https://github.com/EigenOS-Quantum/eigenos-vqcc/blob/main/NOTICE-v7.md)
specifically discloses an unresolved redistribution lineage for two older
DQI files. Those were not used.

We located original source-author publications explicitly granting Apache
2.0 licensing, complete generator data and attribution. Both public binaries
were downloaded and matched full manifest SHA-256 values:

| External author / circuit | Width | Scratch | Bytes | Static operations |
|---|---:|---:|---:|---:|
| Matt Liston, 3c03fa53dd86… | 889 | 49 | 495,618,056 | 58,413,215 |
| Syed Asad Ali, a31716fa3d89… | 890 | 50 | 828,975,592 | 105,702,547 |

Sources: [Liston original generators](https://www.kaggle.com/datasets/mliston/vqcc-milestone-generators-32-30740),
[Syed original portfolio](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio).
Liston's generator archive (version 3) downloaded, SHA-256 pinned and ZIP
integrity passed: 1,822 entries, 1,057 under `generators/dqi/`; LICENSE,
NOTICE and CREDITS are included. Liston's README credits Syed Asad Ali's
underlying source, published work by ThemBones, and others; all attribution
must accompany derivative work. No generator or unrelated external scripts
were executed. Public files are not included in this repository patch.

The static inspector independently checks full file SHA, KMBv2 register
names, widths, types/disjointness, instruction flag/arity counts and bounds
of every operand column. It additionally rejects synthetic malformed
register, truncated column, wrong hash and out-of-range operand controls.

The Google Qualtran project's official PyPI Linux CPython 3.12
[kickmix 1.0.0](https://pypi.org/project/kickmix/) wheel was retrieved and
verified against package metadata, then its native extension loaded in an
isolated local directory. Its SHA differs from the original historical
competition extension. The unmodified APEDP-pinned verifier's register
validation passed on both actual binaries using this newer official runtime,
matching all numeric header counts. A bounded 64-shot smoke on Liston's
actual binary yielded **0 value and 0 phase errors**, but as expected failed
the verifier's default confidence requirement: effective error 0.7500 is
not below 1/16 at log2 delta -128. This is not a full verification PASS,
not a new official score, and not a result for our internal source.
The two published local Liston scores (manifest/default salt and README
full run) differ; neither is independently claimed here.

Best next validation path: recover exact internal source and lifetime trace
from the author's authorized storage, compare source hashes, pin the
historical simulator or explicitly document the newer official runtime,
and run the unmodified full 102,400-shot verifier in a memory-sufficient
environment. The public 889-wire circuit is a distinct externally authored
baseline for comparison, not evidence our own 889 target has been met.

The APEDP verifier also independently admits the later GTC CRT GF4096
candidate at 437 CX +42 CCX (479 gates, 36 wires, zero scratch), improving
on SCIENTIA-X's verified 491 gates. Regional equivalence only.

Receipt: `benchmarks/quantum_compilation/axiom_ir_r1_public_baselines.json`.
Static replay (requires the separately downloaded binary and NumPy):

```sh
PYTHONPATH=. python tests/test_inspect_public_dqi_kmb.py -v
python scripts/inspect_public_dqi_kmb.py liston-3c03fa53dd86.kmb 3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3
```

### External Liston 889-wire 2,048-shot confidence panel

A stronger bounded replay used the same pinned verifier source, exact public
circuit hash, newer official PyPI wheel (1.0.0), default salt and
`log2_delta=-128`; one low-priority worker processed eight 256-shot batches.
Only the memory-intensive reaction-depth diagnostic was omitted in-memory;
the original verifier file, circuit semantics, seed derivation, scoring and
confidence logic were unchanged. The patched source digest
`56c6e7660ea8aacaaad208e63c62ce35ee5cf3926cd538f87ccfe5a70ece839b`
and original hash are recorded, not conflated.

| Local panel | Value errors | Phase errors | Effective error upper bound | Confidence criterion |
|---|---:|---:|---:|---|
| 64 shots, unmodified pinned source | 0/64 | 0/64 | 0.7500 | Not met |
| 2,048 shots, diagnostic omitted | 0/2,048 | 0/2,048 | 0.0423967193 | Met (< 1/16) |

The canonical runtime circuit SHA equals the downloaded file SHA
`3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3`.
The bounded sample measured 333,238.017578125 mean Toffoli-like gates per
shot, and 333,684 static maximum, at 20.58 seconds on one worker. This is
not the official 102,400-shot default panel, not the original competition
simulator build, and not a result for the AXIOM internal missing 89c87e…
source. The local sample score is recorded for reproducibility only; do
not treat it as a new official competition score or compare its confidence
penalty directly to a full-panel score.

Replay receipt: `benchmarks/quantum_compilation/axiom_ir_r1_external_liston_2048.json`.
The script `scripts/run_axiom_ir_dqi_confidence.py` pins both the exact
verifier and installed native extension before executing, uses a 2.5 GiB
virtual-memory ceiling, and accepts only fixed bounded 2,048/4,096-shot
panels. No third-party generator code is run.

### External Syed 890 versus Liston 889: matched local 2,048-shot controls

The Syed file's much larger 829 MB canonical serialization could not fit
the 2.5 GiB process limit when the original verifier wrote to an in-memory
`BytesIO`. This was a resource-cap failure before shots, not a correctness
failure. A disk-backed canonical serialization and streamed SHA-256 resolves
it with identical bytes; full canonical hashes of both candidates exactly
match their pinned originals. The same diagnostic omission remains.
The exact same patched verifier SHA
`008d3727535e8d03c810ca9aae0ed586077e166bbc1e3ae80feeb7a9b6ce3e7f`
was used in both panels. Liston's repeat reproduced its previous entire
local verifier report (including all gate counters) exactly.

| Public candidate | Width | Mean Toffoli-like gates | Value errors | Phase errors | Effective bound | Local elapsed | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Liston 3c03… | 889 | 333,238.017578125 | 0/2048 | 0/2048 | 0.0423967193 | 10.86 s | 648,516 KiB |
| Syed a317… | 890 | 356,981.579589844 | 0/2048 | 0/2048 | 0.0423967193 | 18.19 s | 973,892 KiB |

At their matched confidence penalty, Liston's measured mean T was 6.65%
lower and Q²T was 6.86% lower than Syed's in this bounded local comparison.
The default salt is identical but each circuit hash determines its own
random seeds; this is a matched configuration rather than paired test
inputs. Timing is one sequential local execution per circuit. No official
competition result or change to the missing internal 89c87e… source.

Full receipts: `axiom_ir_r1_external_liston_2048_disk.json`,
`axiom_ir_r1_external_syed_2048_disk.json`, and
`axiom_ir_r1_external_2048_comparison.json` in the same benchmark directory.
Use the bounded replay script with `--disk-canonical` to reproduce.

Additional independent review: GTC's chart resynthesis now yields 391 CX
+42 CCX (433 gates), and its CRT variant 403 CX +42 CCX (445 gates), both
36 wires/zero scratch. Both all 144 bilinear basis pairs and arbitrary
target/phase ANFs were independently certified, with copied immutable
payloads. Regional gate improvement, not a width change.

SCIENTERIA-X's three individual witness-crossing pressure-gap certificates
(`r11-pressure-gap-narrow-receipt.json`) were independently replayed
against the exact saved R4 emitted trace hash 79bf7a01… and hash-matched
historical R3 mandatory lifetime start premises, plus declared virtual
opens/prior resets. No q touch in each gap; direct GF(2) symbolic
substitution reproduces before/after polynomials (q892: 14→16 terms;
q881:11→11; q884:13→13), and all three existing exact branchwise
instrument proofs pass. This does not independently establish a joint
rewrite, later witness or global peak; original raw decoder unavailable.

### R1 joint witness replay and actual GF24 resynthesis

The selected SCIENTIA-X joint first-witness frontier (CCX budget 32)
independently passes a complete local branchwise instrument comparison:
18 data wires, three restored temporary wires, three symbolic HMR/random
outcomes, exact polynomial cap 4096 with no opaque atom. Both instrument
digests match. Removing one conditional phase correction is rejected.
Independent schedule replay reconstructs the native candidate stream
SHA `4f9d0e3e6bd5a98485b58a824b88e206302f9087d78e153c881bb58a98230064`
from the saved projected R4 trace, confirms fresh bit IDs, no original gate
touches released wires, no restoration reads a released control, and
restoration order q881 → q884 → q892 at event 17123. Extra 31 CCX and
56 instructions are exact. The historical pointwise first witness decreases
49→46 scratch according to the upstream lifetime premise; other peaks and
global width remain unproved. The extracted frontier is pinned by the
full upstream receipt hash. Reproduce with:

```sh
PYTHONPATH=. python scripts/verify_axiom_ir_joint_frontier.py /path/to/qdc-r4-projection.json.gz
```

The two later GTC held-out actual GF24 resynthesis payloads also pass
independent basis-pair and compiled arbitrary-target ANF/phase checks:
linear 2023 CX +99 CCX =2122 gates, packed 1967 CX +99 CCX =2066 gates.
Original independently verified arm 2197 gates. All remain 72 total
interface wires, zero extra scratch. Receipt
`axiom_ir_r1_actual24_resynthesis_certificate.json` includes the exact hashes.

### External public 889-wire chart obstruction (actual q874 motif)

A separate APEDP static re-read scanned the exact Liston KMB2 binary and
confirmed its gauge chart: event 15,160,245 is CCX(885,851,874);
12 controlled swaps exchange physical low 840–851 and high 852–863;
an idle interval [15,160,290,45,514,641) spans 30,354,351 events;
12 inverse controlled swaps and final HMR(874) close the flag use.
All 26 native uses matched, and exactly scratch 852–863 and 874
were untouched in the gap (no registered wire untouched). The original
public archive and both source member SHA256 values match, and AST/source
inspection establishes the explicit zero-test/swap and inverse-swap/
zero-flag erasure. No external generator executed. The independent re-read
also reconciled 7,441,705 overlapping peak coordinates out of 8,523,037
from the inherited LOOP epoch/lifetime screen, not independently
re-executing the entire symbolic lifetime scanner.

Exact obstruction: let Q=4096. The nonzero 24-bit pair domain has
Q²−1=16,777,215 elements; normalized low≠0 and arbitrary high codomain
has Q(Q−1)=16,773,120. An injective same-width representation with no
other distinguishing context cannot exist on that **entire** domain.
Deficit Q−1=4095 forces at least one retained binary distinction. The
actual chart has exactly Q−1 two-element fibers (x,0) and (0,x) for
x≠0; all other Q−1 squared fibers are singletons. Independent tests
exhaust all 4,095 collision pairs and both exact tagged inverses.

Merely measuring and resetting the flag in the X basis does not fix
reversibility. For either fixed measured outcome b, two colliding input
columns produce the same normalized basis value with signed amplitudes
[1,(-1)^b]/sqrt(2): branch rank one, versus required rank two. A classical
outcome by itself is not a distinguishing coherent state. The original
flag erasure happens only after the chart is returned, not throughout
the long consumer interval.

This obstruction assumes all input pairs are admissible and no retained
context separates them; the actual DQI legal carry domain remains
unproven. A correct gauge-free alternative must prove a restricted legal
domain (at least 4095 excluded arbitrary inputs under this codomain), a
preserved distinguishing context, or a differently designed consumer
that does not require the nonzero normalized half. No finite sampled
panel, absent collision, proves legal-domain completeness. The
independent falsification interface checks actual candidate encodings
for low-half normalization, preserved context and collisions, and
returns panel-only status even if no counterexample is found.
No 888-wire or whole-circuit claim is made.

Replay:

```sh
PYTHONPATH=. python tests/test_axiom_ir_chart_admission.py -v
PYTHONPATH=. python scripts/verify_axiom_ir_public_gauge.py /path/to/liston-3c03fa53dd86.kmb /path/to/liston-generators.zip /path/to/axiom-ir-r1-public-liston-peak.json
```

Receipt: `axiom_ir_r1_public_gauge_certificate.json`.

Also independently certified GTC's second adaptive actual GF24 payload:
1906 CX +99 CCX =2005 gates, all 576 basis pairs and exact arbitrary-target
ANF/phase, width72 /zero extra scratch. It improves 61 gates over prior
2066 and 192 over original 2197; this is a single regional primitive.
Receipt: `axiom_ir_r1_actual24_second_certificate.json`.

Final GTC GF4096 packed panels independently certify 386 CX +42 CCX
(428 gates) and 384 CX +42 CCX (426 gates), 36 interface wires/zero
additional scratch. All 144 bilinear basis pairs and compiled ANF/phase
contract verified. The final candidate saves 80 instructions over the
first 506-gate GTC arm, not a global decoder cost reduction. Receipt:
`axiom_ir_r1_reference12_packed_certificate.json`.

## R2 actual legal-input falsification and exact regional replays

Pinned public 889-wire artifact SHA 3c03fa53… is parsed independently to
produce a valid KMB prefix exclusive at native event 15,160,278, just
before the first chart CSWAP. Guard depth is zero, the next opcode is
50 (unguarded CSWAP); prefix SHA b90c59b678de9376d286dc63014dba2255a8f72ba84001fa7bdd0b090ff4d4ff.
Header counts and column truncation are recomputed, with exact register
mapping. Independent RS GF(4096, modulus 0x1053, primitive 2) syndrome
generator checked multiplication-by-alpha for all 4,096 elements.
No third-party generator code is run.

Three official-source runtime prefix panels (distinct MBUC and HMR
seeds) match all 64 rows from a separately implemented native 64-lane
basis-value evaluator (different measurement random stream). The
stratified legal words (weights 0,1,2,3,7,17,34,35; eight each) contain
13/64 violations of the prior candidate assumption high MSB=0 when
original low!=0. A weight-two witness e_958=3458, e_1883=3670 yields
low 966/high 3208/flag 0, independently on every seed; the bad bit is
set. The earlier conditional reserved-bit construction is therefore
falsified as a drop-in chart replacement on actual legal prefix states.
The 24 zero carries in this particular stratified panel are reported,
not silently filtered as illegal; zero-pair behavior at low weights
requires separate consideration. Full score or circuit width is not
claimed by these finite panels.

A separate fresh 64-row legal weight34/35 panel has nonzero low and
flag0 on every row; 40/64 violate high-MSB premise, full affine rank12
of high half and rank24 of the pair. Thus **every** fixed nonzero affine
bit constraint on the high half or pair fails on these actual ordinary
states. All 64 rows agree across three official prefix runs and native
basis replay. Original full 889 decoder on the same error/MBUC panel
passes all 64 value and phase checks (bounded local test, not official
confidence or score). These findings do not rule out nonlinear,
context-dependent, restricted-fiber or consumer-redesign methods.

Independent all-ten local joint replays on the public circuit use
hash-bound inherited clean-start TSV and independent signed-step
proof checker; first removed-clean-premise mutation rejected.
Separate source-coordinate sweep confirms 691 unique peak coordinates,
6,822 wire-event coordinates, max24 simultaneous virtualized, longest
contiguous269. This is relative to inherited source scanner premises
and no emitted physical allocation; neither 889 internal nor 888
external width follows.

R2 field kernels independently checked with exact arbitrary-target
ANF and phase, all144/576 basis pairs and omitted-gate negative
controls. GF12 420→413→412 (370 CX,42 CCX) on width36; GF24
1911→1896→1859 (1760 CX,99 CCX) on width72, zero added scratch. Frozen
regional prior 426/2005 retained. No full decoder cost claim.

Replay with pinned public artifact and previously obtained runtime:

    g++ -O3 -std=c++17 scripts/native/axiom_ir_chart_prefix_bits.cpp -o /tmp/chart-bits
    PYTHONPATH=.:/path/to/kickmix-wheel python scripts/verify_axiom_ir_legal_chart.py /path/to/liston-3c03fa53dd86.kmb --native /tmp/chart-bits
    PYTHONPATH=.:/path/to/kickmix-wheel python scripts/verify_axiom_ir_legal_chart.py /path/to/liston-3c03fa53dd86.kmb --native /tmp/chart-bits --high-weight --full-check
    PYTHONPATH=.:/path/to/gtc/src:/path/to/loop/scripts/research python scripts/verify_axiom_ir_r2_public_joint.py /path/to/liston-3c03fa53dd86.kmb /path/to/liston-clean-lifetimes.tsv /path/to/axiom-ir-r1-public-liston-peak.json /path/to/axiom-ir-r2-public-joint.json
    PYTHONPATH=. python tests/test_axiom_ir_r2.py -v

Receipts under benchmarks/quantum_compilation/axiom_ir_r2_*.

Final extended high-weight legal prefix panel: 512 fresh weight34/35
error words, eight 64-shot batches, official runtime and independently
coded native basis-value path match every carry row. One genuine
low=0/high!=0 chart-one case preserved with exact sparse error list,
syndrome and runtime/MBUC seeds; zero zero-carry rows. On 511 ordinary
nonzero-low cases the high-half nonconstant degree≤2 Boolean feature
affine rank is 78/78 and combined pair rank is 300/300. Consequently no
nonzero fixed degree≤2 Boolean polynomial bit is constant on these
ordinary legal states. This rigorously rejects the corresponding fixed
quadratic-marker families, not higher-degree nonlinear encodings,
fiber-dependent markers, context-separated encodings, or source-specific
consumer redesign. Receipt: axiom_ir_r2_extended_rank_panel.json.

Independent LOOP bounded echo consumer check: all 21 GF8 nonzero-mask/
scale-degree cases (0,1,2), 4,096 full basis assignments each, exact
restoration and signed phase from independently implemented GF
multiplication; 86,016 checks. Four GF4096 shared dirty echo macros
independently verified by arbitrary-input exact ANF, full 48-wire
consumer on nine degree/mask arms ×256 finite states spanning zero/
nonzero scale and root branches, exact state and expected phase. Omitted
gate rejected. Source outer/finish degree, read-only independent-word
assumption and consumer alias constraints remain unproven; no actual
decoder replacement or width reduction admitted.
Receipt: axiom_ir_r2_phase_consumer_certificate.json.

Additional replay:

    PYTHONPATH=.:/path/to/kickmix-wheel python scripts/verify_axiom_ir_chart_rank_extended.py /path/to/liston-3c03fa53dd86.kmb /tmp/chart-bits --batches 8
    PYTHONPATH=.:/path/to/loop python scripts/verify_axiom_ir_r2_phase_consumer.py /path/to/axiom-ir-r2-phase-consumer.json

### R2.1 independent cubic finite-witness check

No new prefix execution. Reused the pinned 512-row legal actual prefix
receipt; for the 511 ordinary cases, independently enumerated the
nonconstant square-free Boolean monomials of degrees 1, 2 and 3.
Low and high halves each have full affine feature rank 298/298
(12+66+220). Thus no nonzero fixed degree≤3 Boolean polynomial of
one half can be a constant flag on the actual witnessed ordinary states.
The combined pair has 2324 features and rank510, the sample-size upper
bound, leaving an 1814-dimensional residual finite-sample kernel. We
do not assert combined cubic obstruction. Independent pivot-row
witnesses and constant-repeat zero-rank negative are preserved.
Receipt: axiom_ir_r2_cubic_rank_certificate.json.

R2.1 finite-field depth: independently verified three GTC reordered
payloads as exact arbitrary-target ANF/phase and complete basis-pair
maps, same original gate occurrence multiset. A separate pairwise
enumeration checks every noncommuting controlled-X pair retains strict
source layer order, each physical wire appears at most once per layer,
all occurrences exactly once, and flattening matches the candidate.
Critical dependency and wire-load lower bounds independently recomputed.

| Source | Gates | Fixed-order depth | Reordered depth | Lower bound |
|---|---:|---:|---:|---:|
| GF12 cost | 412 | 120 | 76 | 60 |
| GF12 alternate | 413 | 113 | 76 | 60 |
| GF24 cost | 1859 | 445 | 272 | 173 |

Exact noncommutation edge counts 5265/5282/55817; duplicate/alias
negative controls reject. Sequential isolated cost-arm depth 565→348,
same 2271 gates; logical all-to-all, unit-duration layers only. Physical
routing, gate duration, noise/fault tolerance and full decoder latency
are not established. Receipts under axiom_ir_r21_*.

    PYTHONPATH=. python scripts/verify_axiom_ir_r2_depth.py <source-ff.json> <candidate-ff.json> <layers.json>
