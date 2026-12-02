# APEDP-X — Autonomous Physics, Engineering & Market Discovery Platform

[![APEDP CI/CD](https://github.com/psalmprax/science/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/psalmprax/science/actions/workflows/test.yml)

A scientific discovery and epistemic referee platform combining Lean 4 transcription of candidate laws (not yet machine-checked proof; see below), multi-proposer candidate generation, dimensional analysis, rigorous multiple-testing control (Deflated Sharpe Ratio), anti-snooping holdout guards, and scoped non-fungible promotion state machines.

---

## What APEDP-X Does

- **Epistemic Referee Discipline:** Enforces a strict separation between hypothesis generation and adjudication. Hypotheses cannot judge their own validity or define their own promotion criteria.
- **Lean 4 Transcription and Kernel Check:** Candidate laws are transcribed into Lean 4 and streamed to the Lean compiler (`--stdin`, nothing written to disk). This transcription tree is **not a verification layer**: its measured machine-checked fraction is 0.0, because the generated files declare their own axioms or leave `sorry` (see [`docs/LEAN_FORMAL_STATUS.md`](docs/LEAN_FORMAL_STATUS.md)). A module that declares its own axioms is capped at `P1_CANDIDATE`; no result may be described as formally verified on that basis.
- **Machine-Checked Lean Core (`lean_checked/`):** Separate from the transcription tree, a Lake project pinned to Lean 4.24.0 whose 39 theorems **are** elaborated by the Lean kernel: dimensional-algebra consistency and refutation of candidate law forms, the promotion lifecycle's no-shortcut and failure-halts properties, and the holdout budget's burn-permanence and single-use properties — proved on small models of the referees. The kernel checks the theorems, not the Python: `tests/test_lean_model_conformance.py` is the link, running each model beside the implementation it describes on every short operation sequence (1,884 promotion sequences; 1,554 holdout sequences under each of three budgets) and requiring the same refusals and the same state. `scripts/check_lean_checked.py` re-measures every theorem's `#print axioms` against the committed [`lean_checked/axiom_audit.json`](lean_checked/axiom_audit.json) (only `propext`, `Quot.sound`, `Classical.choice` permitted) and CI runs it with the pinned toolchain. That agreement is bounded and tested, not proved; `Dimensions.lean` has no such counterpart.
- **Competing Multi-Proposer Architecture:** Independent proposers (e.g. `SparseMicrostructureProposer`, `OrderBookResiliencyProposer`, genetic AST regression) submit standardized `CandidateProposal` objects conforming to explicit strategy archetypes (`TAIL_RISK` $\ge 30$ events, `CONTINUOUS_FACTOR` $\ge 85\%$, and `TACTICAL` active fraction strictly in $[5\%, 90\%]$).
- **Deflated Sharpe Ratio (DSR) Trial Accounting:** Implements Bailey & López de Prado (2014) closed-form DSR, tracking cumulative trial counts, variance, skewness, and kurtosis to penalize data dredging and search multiplicity.
- **Full-Lineage Experiment Ledger & Anti-Snooping Guard:** Every candidate trial logs its feature set, hyperparameters, seeds, and dataset slices. A confirmation holdout slice is single-use: it may be inspected by one candidate (`max_holdout_inspections`, default 1), and a slice failed by a candidate is permanently burned. A second candidate, a respelled slice name, or a replacement after a failure triggers `HoldoutContaminationError`. The on-disk ledger is hash-chained, so an edited, removed or truncated entry raises `LedgerIntegrityError` instead of silently un-burning a slice. Pass a content fingerprint (`fingerprint_holdout_slice(data, index=...)`) with the exposure and the slice is identified by its observations as well as its name: the same rows under another name, a sub-window, reordered or dropped columns, or an overlapping date range of the same dataset are all the same holdout. The guard covers ledgers given a `persistence_path`; an in-memory ledger forgets its burns with the process.
- **Six-Stage Scoped Promotion:** Enforces non-fungible sequential verification. Each stage is entered with its evidence (`verify_stage_N_from_*`), and the tracker computes the metrics itself; handing it finished numbers (`verify_stage_N`) is refused unless the tracker was built with `allow_reported_metrics=True`, in which case a passing stage is labelled `..._ON_REPORTED_METRICS` and `is_evidence_backed()` is False:
  1. `MATHEMATICAL_CONSISTENCY` (Lean 4 kernel status + dimensional invariants; see the Lean caveat above)
  2. `PREDICTIVE_RECOVERY` (Cross-validated out-of-sample error reduction)
  3. `UNIQUE_IDENTIFICATION` (Diebold-Mariano test $p < 0.01$ against Kyle/Amihud/Biais/Carhart baselines; literature $R^2 < 0.85$)
  4. `OUT_OF_SAMPLE_TRANSFER` (Un-snooped temporal regimes and cross-asset transfer; the holdout is claimed in a persistent experiment ledger before it is scored)
  5. `ECONOMIC_VALIDITY` (Net Sharpe after fees, breakeven fee hurdles, $DSR \ge 0.95$ from a persistent trial ledger; refused on a hindsight-selected or forward-filled universe)
  6. `REAL_MARKET_PROMOTION` (Live sandbox/prospective execution without degradation; returns must be dated after the stage-5 record)

---

## What APEDP-X Does NOT Establish

To maintain scientific integrity, the platform explicitly acknowledges its empirical and theoretical boundaries:
1. **No Proof of Live Trading Profitability:** While development-period hypotheses (e.g. H-LIK, H-XSC) exhibited strong in-sample statistical recovery, they failed or degraded during prospective real-market confirmation. The platform's gates are designed to catch and reject such false discoveries, not to guarantee alpha.
2. **No Conservative Hamiltonian Physics in Economics:** Financial order flow does not conserve mechanical energy or obey Hamiltonian mechanics. Financial signals are modeled under dissipative, regime-switching microstructure dynamics, not conservative physical laws.
3. **No Domain-Agnostic Equation Generation Without Adapters:** While the epistemic evidence and holdout-gating core is domain-general, actual hypothesis discovery requires domain-specific adapters, units, operational constraints, and realistic baseline registries.

---

## What the system does today, in one table

The route in force behind the product's own 30-second search, on 240 fresh development tables (laws from the
curriculum generator, half at noise 0 and half at 1 %), counted by the owner's rule of 2026-11-29: a report that is
not the law's own form is **wrong** unless it stays accurate on rows from a range twice as wide.

| Noise | Tables | A law reported (coverage) | The law itself | Accurate beyond the table, not the law | Wrong |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | 120 | 70 (58 %) | 70 (100 % of reports) | 0 | 0 |
| 1 % | 120 | 72 (60 %) | 15 (21 % of reports) | 33 (46 %) | **24 (33 %)** |

The limit the system holds itself to is 5 % wrong reports. At noise 0 it reports a law on 58 % of the tables, and
each one is the law. At 1 % noise it reports as often, but only one report in five is the law, and one in three is
wrong. This is development, decides nothing, and covers one generator and one seed. The record is
[`benchmarks/no_switch/rehearsal.json`](benchmarks/no_switch/rehearsal.json), and the work on closing the gap is in
[`docs/WRONG_REPORTS_LEDGER.md`](docs/WRONG_REPORTS_LEDGER.md).

Most rows below were counted the way their plans fixed before 2026-11-29, when a report accurate on its own table
counted as right. Read "recovered" as "the law itself" and every other report as an approximation that may fail
beyond its table.

## Measured status (2026-11)

Each line is one preregistered run, made once, with its outputs committed unedited. The full page,
with the limits, is [`docs/MEASURED_STATUS.md`](docs/MEASURED_STATUS.md).

| Part | Benchmark | Result |
| :--- | :--- | :--- |
| Main search (first pass, PySR, contrast confirmation, adequacy); the default until 2026-11-20 | SRBench, 133 laws | 186 laws reported in 266 runs, 4 not accurate (2.2 %); 69 and 70 of 119 Feynman laws at noise 0 and 1 % |
| **Refined path, the default discovery route** (the main search with physical units, a polynomial library and term pruning) | SRBench, 133 laws | 212 laws reported, none inaccurate on its table, 174 of them the law itself (the other 38 accurate approximations); 78 and 77 Feynman laws; one of its three expectations missed by one law. With four different searches side by side (where four cores are free): 189 recovered, 1 of 224 not accurate. With a memory of reported laws beside the searches (in force since 2026-11-22), on 40 laws of one grammar drawn afterwards: 23 of 80 recovered against 17, none lost, no wrong law |
| **The table route handed counterfeits of a law, scored on what it refuses** (a wrong law costs nineteen right ones; no search engine) | 60 new laws, 360 cases: the law beside its counterfeits or only wrong ones, noise 0, 1 % and 5 % | The route: no wrong law in 141 reports at noise up to 1 %, 16 in 88 at 5 %; score −0.88. With last checks built from a red-team campaign (in force 2026-11-22 to 2026-11-23): 2 wrong in 55 at 5 %, 139 of 146 right laws kept; score 0.60. Reporting the best fit: −18.04. All five expectations held. At 5 % noise the interval for the checks' wrong share reaches 12.5 %. **Their cost behind the four searches on SRBench: 150 of the 193 recovered laws kept (47 of 90 at 1 % noise), nothing inaccurate to stop; one expectation missed, so on 2026-11-23 the owner took them out of the route in force** (on request with `APEDP_TABLE_VOUCHING=first`) |
| **The second version of the last checks, the table route's last step since 2026-11-23** | 100 laws drawn after it: 60 handed over with counterfeits, 40 behind the search stage; noise 0, 1 % and 5 % | Handed: no wrong law in 189 reports, where the route alone reported 19 in 231; 109 of 110 right laws kept at noise up to 1 %, 29 of 30 at 5 %. Behind the search at 5 % noise the route reported 11 inaccurate laws in 31, the checks none in 17; recovered laws kept 26 of 27 at noise up to 1 %, 3 of 4 at 5 %. All five expectations held. Not tested above 5 % noise, where it is known to be weaker than the first version |
| ODE route from 2026-11-21 to 2026-11-22 (the refined path with four searches, a guard against unfittable candidates, and pruning to the data's precision) | 98 chaotic polynomial systems it had never seen (`dysts`), 310 components | 3 of 484 reported laws wrong (0.6 %); 199 and 210 recovered at noise 0 and 1 % against 132 and 201 for the earlier route; all four expectations held. Without those two repairs, on ODEBench: 92 and 73 of 117 recovered, 5.1 % wrong against a limit of 5 %, not adopted there |
| **ODE route in force** (that route with sparse regression as a second source of candidates, and a follow-up experiment where the system can be started again; since 2026-11-22) | 46 systems it was not built on (30 invented, 16 rational), 276 components and noise levels | With the second engine 117 recovered and 3 of 165 reported laws wrong, against 116 and 4 of 164 before; with the experiment 120 (as run, on top of an addition that is not in force: 123 and 6 of 188). All four expectations held and the gains are small. At 1 % noise two of every three reported laws are accurate and are not the law |
| ODE route until 2026-11-21 (one search) | ODEBench, 117 components | 80 and 69 recovered; 4.9 % of reported laws wrong |
| Series route, for return-like data | Simulated series with a planted law | A law in 0 of 40 series that contain none; 31 of 40 where it explains 5 or 20 % of the variance |
| Language model in PySR's place, and configuring PySR | SRBench | Writing the laws: 78 recovered against 152. Configuring the search: 173 against 174 without it. Optional |
| Fault-tolerant state preparation | Steane code, every fault and fault pair enumerated | 275,712 certified circuits at 11 CNOTs; none of the 22,976 shortest encoders is fault-tolerant alone |
| Template engine with the referee | SRBench | 160 of 268 promotions not accurate. With the referee's structure guard: 3 of 113, and the correct promotions kept (103 against 100) |
| Promotion referee on crypto returns | 500 placebo signals; one test claim | 0 placebos passed; the claim (order-flow imbalance) was refused |

Recorded on 2026-12-02 after two automated cold reviews: two audits of eleven published laws of asset returns on the
crypto panel ([`RESULT-LAW-AUDIT-FINANCE-2026-11`](preregistration/RESULT-LAW-AUDIT-FINANCE-2026-11.md) and
[its second batch](preregistration/RESULT-LAW-AUDIT-FINANCE-MORE-2026-11.md)).
- One law fails: `momentum`, measured as an equal-weighted rank correlation, which is not the published portfolio
  metric.
- Three survive: power-law tails, the time-scale asymmetry `cascade`, and a machinery check. Each record says what its
  "survives" does not show: the tail test also passes Gaussian shocks with stochastic volatility.
- The rest are not rejected.
- No claim is filed. A corrected audit is drafted for review (flaw M-53).

For tabular data `apedp_dyn/discovery_l2/vouched_route_v2.py` runs the refined path unless the main
search or the template engine is named, with the second version of the last checks as its last
step (tested up to 5 % noise; `APEDP_TABLE_VOUCHING=off` turns them off);
trajectories and return-like series have their own entry points
(`apedp_dyn/ode/route_in_force.py`, `apedp_dyn/discovery_l2/series_route.py`). The UI shows the
default route beside the template engine's verdict (`apedp_dyn/ui/route_endpoint.py`).

---

## System Architecture

```
                    ┌───────────────────────────────────────────────┐
                    │            Competing Proposer Pool            │
                    │  • Sparse Microstructure (ElasticNet)         │
                    │  • Resiliency (Biais/Large Exponential Decay) │
                    │  • Genetic AST Symbolic Regression            │
                    └───────────────────────┬───────────────────────┘
                                            │ Emits CandidateProposal
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │      FullLineageExperimentLedger (v1)         │
                    │  • Tracks features, params, seeds, slices     │
                    │  • Cumulative trial accounting for DSR        │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                          Six-Stage Promotion Lifecycle                            │
│                                                                                   │
│  [Stage 1: Lean 4 Kernel] ──► [Stage 2: OOS Recovery] ──► [Stage 3: Novelty DM]   │
│            │                                                    │                 │
│            ▼                                                    ▼                 │
│  [Stage 6: Real Market]   ◄── [Stage 5: Economic DSR] ◄── [Stage 4: OOS Transfer]│
│                                                             (Anti-Snooping Guard) │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## Getting Started in 5 minutes

Prerequisites: Git, Python 3.12 with `venv` and pip, and network access for
dependencies. Python 3.10–3.12 is tested in CI. From the repository root, use
this lightweight setup and verification path (POSIX shell):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest tests/test_smoke_imports.py::test_every_source_file_parses tests/test_ci_quality_contract.py -q
```

On Windows, activate with `.venv\Scripts\activate` instead. This verifies source
syntax and CI configuration contracts without Rust, Redis, GPU, or Lean setup;
it does **not** certify native or scientific behavior. First-time dependency
downloads may take longer than five minutes. Do not install `requirements.lock`
(a historical workstation snapshot).

For the full test environment, pinned Rust toolchain, native build/import check,
and Redis integration setup, follow [Contributing: local setup](CONTRIBUTING.md#local-setup).
The existing [Makefile](Makefile) provides `make lint`, `make typecheck`,
`make lint-rust`, `make kernel`, and `make test` once their prerequisites are installed.

## Quick Start

### 1. Running the Automated Test Suite

Run all dynamic tests, canonical ledger verifications, and epistemic benchmarks:
```bash
pytest tests/test_dyn_competing_proposers_and_dsr.py \
       tests/test_audit_open_flaws_remediated.py \
       tests/test_dyn_blind.py \
       tests/test_dyn_canonical_ledger.py \
       tests/test_dyn_native_ga_best.py \
       tests/test_dyn_experiment_ledger_and_benchmarks.py -v
```

### 2. Running the Three-Tier Benchmark Suite

Execute the calibrated benchmark evaluating referee discipline (FPR/CAR/VRR with Wilson CIs), discovery power across effect sizes ($IC \in [0.02, 0.05, 0.15]$), and out-of-distribution transfer:
```python
from apedp_dyn.sandbox.calibrated_benchmark_suite import (
    run_calibrated_referee_benchmark,
    run_calibrated_discovery_benchmark,
    run_transfer_benchmark,
)

# Tier 1: Referee discipline
ref_report = run_calibrated_referee_benchmark(my_referee_fn, n_trials=30)
print(f"FPR: {ref_report.fpr:.2%} (CI: {ref_report.fpr_ci}), CAR: {ref_report.car:.2%}")

# Tier 2: Discovery statistical power
disc_report = run_calibrated_discovery_benchmark(my_proposer_fn, trials_per_condition=15)
print(f"Power at IC=0.15: {disc_report.strong_signal_power:.2%}")
```

### 3. Checking Lean 4 Code In Memory via Streaming `--stdin`

Stream Lean 4 source to the compiler without writing a file. This needs a `lean`
binary on `PATH` (or in `~/.elan/bin`); without one the call fails closed and
reports `P0`, it does not report success:
```python
from apedp_dyn.epistemic.lean_universal_bridge import LeanUniversalBridge

code = "theorem tautology (p : Prop) (h : p) : p := h"
result = LeanUniversalBridge().verify_raw_lean_code_in_memory(code)
print(f"Claim status: {result.proof_claim_status.value}, kernel exit code: {result.kernel_exit_code}")
```

### 4. Inspecting Canonical Preregistered Settings

The authoritative source of truth for preregistered thresholds is frozen at [`specifications/canonical_preregistered_spec_v1.json`](specifications/canonical_preregistered_spec_v1.json) and guarded by SHA-256 verification in [`apedp_dyn/conf/canonical_spec.py`](apedp_dyn/conf/canonical_spec.py).

---

## Required checks and CI status matrix

Expected checks, not a live pass/fail report. Commands run from the repository
root unless noted; see [CONTRIBUTING.md](CONTRIBUTING.md#checks-matching-ci) for
environment setup and scope limitations.

| Check | Command / scope | Actual workflow and job |
| --- | --- | --- |
| Python lint | `make lint`: the full configured Ruff ruleset on `apedp/`, `apedp_referee/`, `apedp_mmlm/`, `tests/`, `apedp_dyn/conf/` and three FAROS/preflight/mutation scripts; every other path held to its pinned count by `scripts/check_quality_baseline.py`, which may only go down | [APEDP CI/CD](.github/workflows/test.yml), `python-quality` (Python 3.12) |
| Type checks | `make typecheck`: strict mypy on `apedp_dyn/conf/paths.py`, `apedp_referee/canonical_spec.py`, `apedp_dyn/conf/benchmark.py`, `quantum_compilation/faros_runtime.py` and `kickmix_builds.py`, and the FAROS builder and native-preflight scripts; the rest of the repository is held to its pinned mypy count by the same baseline | [APEDP CI/CD](.github/workflows/test.yml), `python-quality` |
| Rust quality/unit tests | `make lint-rust`; `cargo test --workspace --locked` | [APEDP CI/CD](.github/workflows/test.yml), `rust-quality` |
| Native build and smoke | `maturin develop --locked --manifest-path rust/apedp-kernel/Cargo.toml`, bridge availability assertion (`APEDP_REQUIRE_NATIVE=1`, so a missing kernel fails rather than skips), `python -m pytest tests/test_smoke_imports.py -q -x`, then test collection | [APEDP CI/CD](.github/workflows/test.yml), `test` (Python 3.10/3.11/3.12) |
| MMLM and evidence contracts | MMLM tokenizer, tensor fitting and architecture tests; FAROS evidence and runtime tests, before the full suite | [APEDP CI/CD](.github/workflows/test.yml), `test` |
| Scientific evidence | `python benchmarks/check_scientific_drift.py`; `python -m pytest tests/test_scientific_recovery.py tests/test_dyn_rime_known_truth.py -q -m scientific_regression` | [APEDP CI/CD](.github/workflows/test.yml), `test` |
| Referee in isolation | `apedp-referee` installed into an environment with numpy, scipy, pandas and pytest only, its tests run from outside the checkout; the governance manifest, Lean axiom audit and generated audit artefacts as separate jobs | [APEDP CI/CD](.github/workflows/test.yml), `referee-core`, `governance-manifest`, `lean-checked`, `audit-artifact-drift` |
| Research models | Hash-pinned (`requirements-research.lock`) rounding, normalisation and parity checks, without native dependencies | [APEDP CI/CD](.github/workflows/test.yml), `research-models` |
| Regression/integration | `python -m pytest tests/ -v --tb=short -n auto -x -m "not integration and not scientific_regression"`; separate `-m integration` run with Redis | [APEDP CI/CD](.github/workflows/test.yml), `test` |
| Security | Bandit medium+ on `apedp/` and `apedp_dyn/` (vendored Qualtran excluded); CodeQL over detected repository languages | [APEDP CI/CD](.github/workflows/test.yml), `test`; [CodeQL](.github/workflows/codeql.yml), `Analyze` |
| Distribution builds | Locked maturin builds for Linux/macOS/Windows; `python -m build` from each `packages/<package>/` | [Cross-Platform Native Wheels](.github/workflows/wheels.yml), `linux-wheels`, `macos-wheels`, `windows-wheels`, `sdist`, `python-packages` |

For pull requests, configure branch protection to require `Python quality`,
`Rust quality`, every Python-version leg of `test`, and `mutation-battery` from
the **APEDP CI/CD** workflow, plus `Analyze` from **CodeQL** after its first
successful run. The `test` matrix depends on both quality jobs.
`build` and `deploy` run on `master` only and are not pull-request checks;
`deploy` also needs the repository variable `DEPLOY_TO_FLY` set to `true`
(it is not set: deploying is off until the owner turns it on). The
**Cross-Platform Native Wheels** workflow has PR path filters (Rust, Cargo
manifests/lockfile, packages, or its own workflow), so it is not expected on a
documentation-only PR; it also runs on master/main pushes, version tags, or
manual dispatch. Workflow files do not configure branch protection: repository
administrators select required checks in GitHub settings.

### Coverage policy

There is no repository-wide numeric coverage target. CI enforces at least 95%
branch coverage for the restricted expression evaluator with focused tests;
`tools/coverage_audit.py` remains an advisory report for the wider codebase.
Keep or add focused tests for changed behavior and review coverage alongside
test quality rather than treating a percentage as proof of correctness.

### Flaky-test handling

CI does not automatically retry failing tests. Capture the workflow run URL,
failing step, and relevant environment details before rerunning a suspected
transient failure. Reproduce it locally when possible; file an issue with the
evidence if it recurs, and route it to the current review owner in
[CODEOWNERS](.github/CODEOWNERS). Do not treat a rerun as a fix or suppress a
deterministic regression.

## Repository layout and module ownership

See the [repository structure policy and cleanup guide](CONTRIBUTING.md#repository-structure-policy)
for canonical code, docs/specs, data/benchmarks, outputs, and experiment zones.
The [module ownership/responsibility map](CONTRIBUTING.md#module-ownership-and-responsibilities)
explains `packages/`, `crates/`, the active `rust/` kernel, and `apedp*` boundaries.
Reviews route to `@psalmprax` via [CODEOWNERS](.github/CODEOWNERS).
Existing imports, persisted evidence, and directory paths are unchanged.

## APEDP-Q Benchmark I: the 62-qubit bar and why 89 is this design's floor

The quantum-compilation arm submits to Google Quantum AI's verifiable circuit compilation
competition. Benchmark I asks for a reversible circuit for `1/sqrt(x)` on
`x in [1, 3,133,452]`, scored as `Q x (Toffoli-equivalents + T/4)` against a reference cost
of 2,076,774.23. Our pinned entry is **89 qubits at 157,601.08** (official `PASS`,
200,540,928 shots, worst error/tolerance 0.9996227, `sha256 ce04c9d5…`).

The best public artifact is **62 qubits at 100,569.53**, 1.57x better, and it wins while its
static stream is *larger* than ours (1,495 Toffolis against 1,466). The score is a product,
so width dominates: at Q = 62 one qubit is worth 26.2 Toffoli-equivalents, and on the
25,600-shot basis where our rebuild reads 157,605.5, **84% of the 57,036-point gap is width
alone** (our own 1,770.8 te at their Q would score 109,789.5). Matching their Q would put us
at 99,165 — the bar is reachable at **Q = 56 with no gate cut at all**, and out of reach at
Q = 62 without shedding 148.7 te.

| Q | 62 | 56 | 48 | 40 | 32 |
|---|---|---|---|---|---|
| toffoli-equivalents allowed to match 100,569.53 | 1,622.09 | 1,795.9 | 2,095.2 | 2,514.2 | 3,142.8 |
| versus our 1,770.8 | 148.7 over | 25.1 spare | 324.4 spare | 743.4 spare | 1,372.0 spare |

### Where the 89 qubits are

Instrumenting the builder per qubit id: at the peak 71 named qubits are live (22 `x`,
21 phase accumulator, 12 residual, 7 coarse, 6 curvature, 5 flags) and `folded_gadd`
allocates 18 carries on top of them. Those 18 carries are the whole distance between us and
the public circuit's 40 working qubits — the arithmetic is 49 registers either way.

### Three levers, each measured shut

| lever | measured | why it fails |
|---|---|---|
| segment the 21-bit carry chain | Q 76 at +56 Toffolis, i.e. 138,837 | aborts in the exact-domain compiler (`Scratch function is not zero`, `portable_exact_domain.py:285`). A segment's carry-out is consumed by the next segment and preserved there, and a carry-out is a majority of three qubits, not an AND, so `del_and` cannot clear it. Only a Z-basis measurement would, and this pinned build has no `mr` — the same missing surface that blocks the DQI arm — while `hmr` is not phase-safe. |
| record-restore the registers | Q ≈ 60 at `te ≈ 2,171`, i.e. 130,260 | rebuilding `residual`, `c2` and `coarse` on demand costs 328 + 39 + ~30 Toffolis per shot at measured decision-diagram node counts, so it is 1.21x better than our entry and still 1.30x behind 100,569.53 |
| phase the digits serially | 34,997 Q / 101,914 T at 22 bits | each digit's function grows x3.2 per two input bits, and sharing one multi-output plan across digits measures *wider* at every k from 3 to 9 (1.4-1.5x) for 1% of the Toffolis |

A fourth saving was cheaper to price than to build: the polynomial correction is 8
signed-digit rows, but every single-row drop lands between 1.14x and 48x the verifier's
tolerance, and all 8 rows together are only 132 of the 1,466 Toffolis. The largest block in
the stream is the 14 outer-row 21-bit accumulation at 560, 38% of it.

### What the verdict is, and what it is not

`89 / 1,770.8 / 157,601.08` is the endpoint of *this* arithmetic, not a waypoint: every way
out of it is either blocked by a missing opcode or priced at a loss. Beating 100,569.53
needs a schedule that never holds a 21-bit accumulator, a 12-bit residual and a curvature
word at once — a rewrite, not a tidy-up. It is also scoped: the ceiling is a statement about
the APEDP-Q / SABLE search space, not about the competition, and the champion's 0.999623 of
tolerance leaves no room for further approximation.

### A loop in which a model may rewrite the circuit

`apedp_dyn/evolution/circuit_task.py` hands a circuit's lines to code written by a model and
has the competition's own verifier judge what comes back, on 4,096 inputs, then a million, then
every input; never with a salt, so a circuit that leads still needs the one salted run.
**No model has driven it.** With scripted replies, on a simulator built here from the pinned
sources (its bytes differ from the pinned build, so none of this is a receipt), a renaming of
qubits made the competition's 260-qubit reference circuit 4.2 % cheaper and passed on every
input, and on the 89-qubit circuit the same renaming found nothing: 89 qubits are in use at
once. That is this section's verdict again, reached by another route. What a model would have
to write is another schedule of the arithmetic, from 27,381 lines that carry no notes.

Full record: [`docs/INVSQRT_SUB62_DESIGN.md`](docs/INVSQRT_SUB62_DESIGN.md) (per-lever
measurements, the build log, and the reproduction commands),
[§5 of the frontier audit](docs/invsqrt_frontier_and_portfolio_synthesis.md) (the
25,600-shot basis and the public artifact's provenance), and
[`kaggle/README.md`](kaggle/README.md) (the submission route).

---

## Key Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md): Component boundaries, evidence flow, and holdout firewalls.
- [`CHANGELOG.md`](CHANGELOG.md): Keep a Changelog history and unreleased changes.
- [`RELEASING.md`](RELEASING.md): Release checklist, SemVer, tagging, and rollback guidance.
- [`SECURITY.md`](SECURITY.md): Vulnerability reporting and supported-version policy.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): Setup, checks, repository structure policy, cleanup guide, and module ownership.
- [`docs/adr/README.md`](docs/adr/README.md): Architecture decision records and review process.
- [`AGENTS.md`](AGENTS.md): Repository guidelines and integrity rules for AI coding assistants.
- [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md): Complete module-by-module reference and status index.
- [`docs/MEASURED_STATUS.md`](docs/MEASURED_STATUS.md): What has been measured, by which preregistered run, and the known limits.
- [`docs/SYSTEM_FLAWS_AUDIT.md`](docs/SYSTEM_FLAWS_AUDIT.md): Register of known defects and what was done about each.
- [`docs/apedp_discovery_engine_ledger_and_benchmarks_audit.md`](docs/apedp_discovery_engine_ledger_and_benchmarks_audit.md): Engineering audit mapping guarantees to tests.
- [`docs/INVSQRT_SUB62_DESIGN.md`](docs/INVSQRT_SUB62_DESIGN.md): Benchmark I width ceiling — the 62-qubit bar, where the 89 qubits are, and the three levers measured shut.

## Releases and versioning

Published artifacts follow Semantic Versioning independently; the current
metadata versions are not a promise that all packages share a release number.
See [RELEASING.md](RELEASING.md) for preflight checks, changelog updates, and
tagging policy.
