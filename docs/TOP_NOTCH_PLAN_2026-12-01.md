# APEDP-X / CPMD — A Concrete Plan to Make the Repository Top Notch

**Prepared:** 2026-12-01 · **Branch:** `stage` @ `a1432f5c` · **Scope:** 90 days of work, sequenced, with exact artifacts and pass/fail commands.
**Status of this document:** advisory. Nothing in it is in force until the owner says so (AGENTS.md §1.5).

---

## 0. What "top notch" means here — six checkable criteria

"Top notch" is not a vibe; it is six statements that can each be proved or disproved by a command. Every phase below exists to move exactly one of these from red to green.

| # | Criterion | Where it stands now | Target | Proof |
|---|---|---|---|---|
| **C1** | Every headline number is reproducible by one command and traceable to a claim record | Headline numbers live in prose in `docs/MEASURED_STATUS.md`; `make reproduce` runs six unrelated test files and verifies no number at all | Every number in the headline doc is emitted by a script from a committed artifact, and the run fails if any drifts | `make headline` exits 0 and its output is byte-identical to the committed record |
| **C2** | "We report few wrong laws" carries a statistical guarantee, not a point estimate | Point estimate only: 212 reported / 0 inaccurate / 174 the law. No guaranteed false-discovery rate | A calibrated abstention rule with a stated, testable risk bound | The bound holds on a holdout the calibrator never saw |
| **C3** | The referee core is small, importable, tested and versioned | `apedp_referee` v0.1.0, 9 core modules, one test file, no API snapshot, no wheel published | v1.0.0: frozen public API, property tests, fault injection on the ledger, wheel built in CI | `pip install` the wheel in a clean venv and run the core tests |
| **C4** | Governance artifacts are *in force* and machine-verified | `FLAW-01` open: spec on disk hashes to `a8177b25…f37329`, the signed manifest seals `a6d026f3…3f6d47`; signing request §8 is unexecuted | Trustees re-sign; CI fails if any pinned artifact drifts from the seal | `governance-manifest` job green against the new seal |
| **C5** | The CI surface is small enough to run and trust | 70 workflow files; `test.yml` alone has 13 jobs; repo is 3.8 GB excluding `.git`/`.venv` | ≤ 8 workflows, four installable packages, test suite inside a stated time budget | `tests/test_suite_budget.py` passes; a fresh clone is ≤ 150 MB |
| **C6** | Nothing that was built is silently out of force, and the docs say what runs | `fitted_class_route.py` and `path_fit_screen.py` exist as plausible-looking paths with no record of whether they run; M-53 lists Rust kernel functions that do not do what their names say; 189 `docs/*.md` | A register of built-but-not-in-force code, or its deletion; docs reduced to ~30 live files with a declarative front page | `docs/BUILT_NOT_IN_FORCE.md` matches a script's inventory; no dead doc claims a live route |

Non-goals: more proposers, more thresholds, more integrations. The repository does not have a capability problem; it has a **traceability and surface-area** problem.

---

## 1. Verified baseline (read-only facts this plan is built on)

- 1,610 Python files, ~377k LOC, 684 collected test entries, 189 `docs/*.md`.
- Disk: 3.8 GB excluding `.git` and `.venv` — `target/` 2.0 GB, `apedp_dyn/` 1.1 GB, `build/` 288 MB.
- CI: 70 files in `.github/workflows/`. `test.yml` jobs: `python-quality`, `rust-quality`, `referee-core`, `governance-manifest`, `audit-artifact-drift`, `lean-checked`, `research-models`, `test`, `all-but-signature`, `build`, `deploy`, `build-kernel-wheel`, `publish-kernel-wheel`, `mutation-battery`.
- `Makefile` targets: `lint`, `typecheck` (`-core`/`-baseline`), `test-referee-core`, `reproduce`, etc.
- `pyproject.toml` (root): markers `fast`/`slow`/`integration`/`smoke`/`scientific_regression`; `xfail_strict = true`; strict mypy on 7 files with `follow_imports = "skip"`.
- `hypothesis` appears **nowhere** in the repo or its dependency tree.
- `tests/referee_core_manifest.py`: 9 `CORE_MODULES`, `PACKAGE_TESTS = ("apedp_referee/tests/test_apedp_referee.py",)`.
- `apedp_dyn/discovery_l2/report_share.py` already ships `upper_bound(wrong, reported, confidence=…)`, `verdict(wrong, reported)` and `reports_needed(wrong)` — the arithmetic for C2 exists; what is missing is calibration and a preregistered risk target.
- `python` is not on PATH in the shell used for this audit; use `python3`.

Headline numbers to be brought under C1:

| Quantity | Value |
|---|---|
| Refined route | 212 reported / **0** inaccurate / 174 the law |
| Portfolio route | 189 reported / 1 of 224 inaccurate |
| LLM writer | 78 correct laws |
| PySR baseline | 152 correct laws |
| LLM controller | 173 correct laws (vs 174 achievable) |
| ODE route | 3 of 484 wrong (0.6 %) |
| v1 selective route (pulled 2026-11-23) | cost 150 of 193 kept laws and stopped nothing |
| Red-team replay, before → after | 4,654 reports, 238 wrong (5.1 %) → 17 wrong (0.4 %) |

---

## Phase 0 — Claim registry (serves C1)

**Goal.** One file that lists every number the project is willing to defend in public, where it came from, and the command that reproduces it.

**Artifacts**

1. `claims/registry.json`

   ```json
   {
     "version": 1,
     "claims": [
       {
         "id": "REFINED-PRECISION-2026-11",
         "statement": "On the development corpus, of 212 laws reported by the refined route, none is inaccurate; 174 are the generating law.",
         "value": {"reported": 212, "inaccurate": 0, "is_the_law": 174},
         "artifact": "benchmarks/<actual refined-route result file>.json",
         "producer": "scripts/report_confusion.py",
         "command": "python3 scripts/report_confusion.py --route refined --json",
         "recorded": "2026-11-30",
         "reenacted_by": "tests/test_claims.py"
       }
     ]
   }
   ```

   The `<actual …>` placeholder must be filled from the artifact actually on disk — do not describe a file that is not verified there (AGENTS.md §1.4).

2. `scripts/check_claim_registry.py` — copy the structure of `scripts/check_preregistration.py`: a `FROZEN` tuple of registered ids, a `--write` mode that regenerates the derived digest, a verify mode that recomputes and compares, and a `DIGEST.json` beside the registry.

3. `tests/test_claims.py` — for each claim, run its `producer`/`command` in-process and assert the emitted value equals the registered value. One test per claim, parametrised over the registry, so adding a claim adds a test automatically.

4. Make target: `claims: python3 scripts/check_claim_registry.py && python3 -m pytest tests/test_claims.py -q`.

**Acceptance:** introduce a one-digit change into any committed artifact → `make claims` fails and names the claim id. Revert → passes.

**Effort:** 1.5 days. **Depends on:** nothing.

---

## Phase 1 — Headline document and confusion matrix (serves C1)

**Goal.** Replace the four non-commensurable KPI sentences currently sitting in one row of `docs/MEASURED_STATUS.md` (line 51) with a single table that a sceptical reader can audit column by column.

**Artifacts**

1. `scripts/report_confusion.py` — reads the committed result JSONs and emits, per route, a 2×2 matrix over **(reported / not reported) × (is the law / is not the law)** with the following six columns so nothing is hidden in a ratio:
   - reported and is the law
   - reported and is not the law
   - reported but abstained-on
   - not reported but is the law (missed)
   - not reported and not the law (correct silence)
   - explicit abstentions

   Also prints, for each route: the naive baseline ("report everything"), the always-abstain baseline, and the same table broken out **per noise level and per noise shape** (the arenas in `benchmarks/red_team_checks_campaign.json`: `measured`, `noise_level`, `noise_shape`, `few_rows`, `sampling`).

2. `docs/HEADLINE.md` — generated body, hand-written preamble. Three paragraphs maximum: what is measured, what is not, what the reader should not conclude. Every number carries its claim id from Phase 0.

3. `docs/MEASURED_STATUS.md` — reduced to a pointer to `docs/HEADLINE.md` plus the historical log.

4. Make target `headline`, and a CI check that `docs/HEADLINE.md` is byte-identical to freshly generated output (same pattern as artifact-drift).

**Acceptance:** `make headline` → `git diff --exit-code docs/HEADLINE.md` is clean.

**Effort:** 2–3 days. **Depends on:** Phase 0.

---

## Phase 2 — A real selective-risk guarantee (serves C2) — *may legitimately fail*

**Goal.** Convert "0 of 212 were wrong" into "with confidence 1−δ, the share of wrong laws among those we report is at most α" — and put the machinery behind that sentence where a reader can check it.

**Artifacts**

1. `specifications/selective_reporting_v1.json` — a new threshold file, not an edit to a frozen one. Canonical spec and `discovery_checks_v1.json` are sealed/frozen; `discovery_checks_additions_v1.json` is frozen by PREREG-MMLM-ORDER-2026-11. So this takes a **new** file and a **new** pinning module, plus a `CHANGELOG.md` entry and the owner's word (§1.5).

2. `apedp_dyn/conf/selective_reporting.py` — copy the pinning template from `apedp_dyn/conf/discovery_checks_additions.py` exactly: `SPEC_PATH`, `SPEC_ID`, `PINNED_SHA256`, `load()` raising `SelectiveReportingIntegrityError`, `manifest_status()`. Named constants:

   | Name | Value | Meaning |
   |---|---|---|
   | `RISK_TARGET` | 0.02 | α: at most 2 % of reported laws may be wrong |
   | `DELTA` | 0.05 | δ: confidence 95 % |
   | `MIN_CALIBRATION_WRONG` | 30 | refuse to calibrate below this many observed wrong laws |
   | `CALIBRATION_FRACTION` | 0.5 | split-conformal calibration share |

3. `apedp_dyn/discovery_l2/calibration.py` — split-conformal calibrator:
   - `fit(scores, wrong) -> Threshold` where `scores` is a per-report nonconformity score (e.g. 1 − test R², or a vouch margin),
   - `threshold` chosen as the ⌈(n+1)(1−α)⌉-th smallest calibration score, so the guarantee is finite-sample and distribution-free,
   - `apply(threshold, scores) -> mask` (report / abstain),
   - `report(mask, wrong) -> dict` delegating to the existing `upper_bound` / `verdict` / `reports_needed` in `apedp_dyn/discovery_l2/report_share.py` so there is **one** implementation of the arithmetic,
   - abstain cleanly (with a named reason) whenever calibration has fewer than `MIN_CALIBRATION_WRONG` wrong laws.

   No new dependency: pure numpy, matching the rest of the L2 layer.

4. `preregistration/PREREG-SELECTIVE-RISK-2026-12.md` — frozen before the confirmatory run, and containing, per AGENTS.md §1.6:
   - denominators fixed in advance (which corpus, which arenas, which seeds),
   - the exact statistic and the exact acceptance inequality,
   - **what each outcome proposes**: adopt / keep on request / not adopt,
   - a **post-freeze red-team trap arm**: an adversarial search aimed at the frozen calibrator *after* freezing, so the blind test includes traps the check was not developed against. Without this, the test measures in-distribution performance and must say so.

5. A separate reviewer who did not build the calibrator checks it cold before freeze and again before the result is recorded; findings and dispositions go into the record.

**Acceptance:** on a held-out slice the calibrator's reported set satisfies `upper_bound(wrong, reported, confidence=1−DELTA) ≤ RISK_TARGET`, and the run records what it abstained on.

**Forecast — read this before committing.** M-48 says the development count withheld 23 of 35 right laws in order to remove 13 of 17 wrong reports. If that ratio carries over, a 2 % risk target at acceptable power may be **infeasible**, and the honest outcome is to record the failure and keep the current default. That is a successful Phase 2, not a failed project. Budget for it.

**Effort:** 6–8 days plus review. **Depends on:** Phase 0; **gated** on the owner's word for a new threshold.

---

## Phase 3 — Harden the referee core (serves C3)

**Goal.** Make `apedp_referee` something an outside team can `pip install` and rely on, at version 1.0.0.

**Artifacts**

1. Add `hypothesis` as a **dev-only** dependency (it is currently absent from the whole tree) and write property tests for the invariants that matter:
   - burning a `(dataset_id, slice_id)` slice is idempotent and irreversible,
   - a second confirmation attempt on a burned slice raises `HoldoutContaminationError` and never mutates the ledger,
   - the six-stage lifecycle never skips a stage, whatever the input ordering,
   - trial-ledger append is order-independent and duplicate-safe,
   - strict proposer/referee separation: importing any proposer module from `apedp_referee` fails (extends `tests/referee_core_manifest.py`, which already enforces that the package imports nothing from the rest of the repo).

2. `apedp_referee/tests/test_ledger_faults.py` — five fault-injection cases, each asserting a *specific* error type and a *clean* ledger afterwards: truncated ledger file; duplicated trial id; out-of-order stage write; slice burned by a different candidate; process kill between stage write and commit (simulated by monkeypatching the commit step to raise).

3. `apedp_referee/api_snapshot.json` + `test_api_snapshot.py` — the public surface (module, class, function, signature) serialised and diffed. Any change to it is a deliberate, reviewed edit. Basis: the existing `tests/referee_core_manifest.py` `CORE_MODULES` tuple and `PACKAGE_TESTS`.

4. `apedp_referee/pyproject.toml` → `version = "1.0.0"`, plus a CI job `referee-wheel` that builds the wheel, installs it into a clean venv, and runs `PACKAGE_TESTS` against the *installed* package rather than the source tree.

**Acceptance:** `python3 -m build apedp_referee && pip install dist/*.whl` in a fresh venv, then `pytest apedp_referee/tests -q` green; `test_api_snapshot.py` green; `referee-wheel` job green.

**Effort:** 5–7 days. **Depends on:** nothing (parallel with Phase 2).

---

## Phase 4 — Governance actually in force (serves C4)

Three sub-phases; 4a is the only one that needs other people.

### 4a. Trustee ceremony (blocking, external)

Execute `docs/GOVERNANCE_RESIGNING_REQUEST.md` §8: 2-of-3 trustees sign the combined digest `2c3f7268c1698e71bede3417e4180e845c1fbc7b32f61b87dd32cea148ab73bb`, closing FLAW-01. Use §5's acceptance commands as the definition of done. AGENTS.md §1.3 adds that the trustees should sign `specifications/discovery_checks_v1.json` in the same ceremony, which the current manifest does not cover.

**This phase cannot be done by an agent.** It needs two humans. Everything else in the plan can proceed while it waits, but C4 stays red until it happens.

### 4b. `docs/GOVERNANCE_CUSTODY.md` (1 day)

Who holds which artifact, which command verifies it, what the recovery procedure is if a signer is unavailable, and a table mapping each pinned file → pinning module → hash → signing status. This is the document that answers "how would we know if this had been tampered with?" without reading source.

### 4c. Review records become checkable (2–3 days)

- `docs/REVIEW_TEMPLATE.md` — the §1.6 fields: plan denominators, limits, consequences, every number checked against raw outputs, findings, dispositions, reviewer identity, date.
- `scripts/check_review_record.py` — for every preregistration in `preregistration/`, require a matching review record with all fields non-empty and the reviewer distinct from the author recorded in the plan.
- CI job `review-record`, added to the required set.

**Acceptance:** delete a field from any review record → CI fails naming the file and field.

---

## Phase 5 — Shrink the surface (serves C5)

**Goal.** 70 workflow files is not a CI setup; it is an archaeology site.

1. `docs/WORKFLOW_INVENTORY.md` — every one of the 70, with: what triggers it, what it proves, when it last ran, and a disposition (`keep`, `merge into X`, `delete — superseded by Y`, `delete — never ran`). 2 days of inventory, and it will be the most valuable document produced this quarter.

2. Collapse to ≤ 8 workflows. Suggested set: `quality.yml` (lint + typecheck), `test.yml` (tiered suite), `referee.yml` (core + wheel), `governance.yml` (manifest + review-record + claims + headline drift), `bench.yml` (the six `reproduce` targets and any benchmark runs, folded in from the scattered matrix jobs), `kernel.yml` (Rust build/publish), `lean.yml`, `release.yml`.

3. Split the repository into four installable packages with explicit dependency arrows: referee core → discovery/L2 → domain verticals → API. Target: fresh clone ≤ 150 MB, which means getting `target/` (2.0 GB), `apedp_dyn/` (1.1 GB) and `build/` (288 MB) out of version control or behind LFS.

4. Test tiers using the markers already declared (`fast`, `slow`, `integration`, `smoke`, `scientific_regression`) plus `tests/test_suite_budget.py`, which fails if the default suite exceeds a stated wall-clock budget. Tiering without a budget check regresses within a month.

**Acceptance:** `.github/workflows/*.yml` count ≤ 8; `pytest -m "not slow and not integration"` under budget; clone size measured and recorded.

**Effort:** 8–10 days, mostly inventory and de-duplication. **Depends on:** Phase 3 (so `referee.yml` can wrap the new wheel job).

---

## Phase 6 — Built but not in force (serves C6)

**Goal.** Stop the repository from containing code that looks like a live route and is not one.

1. `docs/BUILT_NOT_IN_FORCE.md` — a register with one row per module: path, what it would do, why it is not in force, who decided, and a link to the owner's word. Seed it with `apedp_dyn/discovery_l2/fitted_class_route.py` and `apedp_dyn/discovery_l2/path_fit_screen.py` (M-49).

2. A script that keeps the register honest: any module reachable from the default pipeline must **not** appear in it, and any module in it must not be imported by a default path. Wire into the same CI job as Phase 4c.

3. M-53: Rust kernel functions that do not do what their names say. Each is either renamed to match behaviour, fixed and re-benchmarked, or deleted. No third option — a misleading name in a numerics kernel is worse than a missing function.

**Acceptance:** register ↔ import-graph agreement test green; M-53 closed in `docs/SYSTEM_FLAWS_AUDIT.md` with a per-function disposition.

**Effort:** 3–4 days. **Depends on:** Phase 4c (shared CI job).

---

## Phase 7 — Documentation that states, rather than claims (serves C6)

1. Archive 189 `docs/*.md` down to ~30 live ones. Archive, don't delete: a dated `docs/archive/` keeps replication history intact.
2. Rewrite the front page (`README.md`) declaratively: what runs, what is measured, what is guaranteed, what is not, and where each of those is proved. No adjectives.
3. Every live doc carries a status line — `production` / `experimental` / `audit-only` / `deprecated` — using the §3 vocabulary already in AGENTS.md.
4. Update `docs/DOCUMENTATION.md` for every module this project adds (required by §1.4).

**Effort:** 4–5 days. **Depends on:** Phases 5 and 6 (it describes their outcome).

---

## Sequencing and the three gates

```
Phase 0 (claims) ──► Phase 1 (headline) ──► Phase 2 (selective risk) ──┐
                                                                       │
Phase 3 (referee 1.0.0) ───────────────────────────────────────────────┤
                                                                       ▼
Phase 4a (trustees) ══ GATE ══════════════════════════════► Phase 4b/4c
                                                                       │
                                        Phase 5 (workflows) ◄──────────┤
                                        Phase 6 (built-not-in-force) ◄─┤
                                        Phase 7 (docs) ◄───────────────┘
```

**Gate 1 — owner's word (Phase 2).** A new threshold file, a new pin. AGENTS.md §1.5: record the result, write the proposed change, state it, leave the default unchanged until agreed.

**Gate 2 — trustees, 2-of-3 (Phase 4a).** Not something an agent can execute. C4 cannot go green without it.

**Gate 3 — the preregistration may say "not adopt" (Phase 2).** If the conformal calibrator cannot hold 2 % risk at useful power, the plan's own preregistered consequence is to keep the current behaviour. That gate is a feature.

---

## Effort summary

| Phase | Effort | Blocking? |
|---|---|---|
| 0 Claims registry | 1.5 d | no |
| 1 Headline + confusion | 2–3 d | no |
| 2 Selective risk + prereg | 6–8 d + review | **owner's word** |
| 3 Referee core 1.0.0 | 5–7 d | no |
| 4a Trustee ceremony | external | **2-of-3 trustees** |
| 4b Custody doc | 1 d | no |
| 4c Review records | 2–3 d | no |
| 5 Workflow shrink | 8–10 d | no |
| 6 Built-not-in-force | 3–4 d | no |
| 7 Docs | 4–5 d | no |

Roughly **33–45 engineering days** plus two human gates. Phases 0, 1, 3 and 4b/4c can start immediately and in parallel.

---

## What I would not do

- **No new proposers or domain verticals.** The bottleneck is not hypotheses; it is knowing which reported ones are wrong.
- **No borrowing a threshold.** If no named entry in a pinned file means what a new check needs, add one with its own pin, `CHANGELOG.md` entry and the owner's word (§1.3) — never reuse a value because it fits.
- **Do not edit `canonical_preregistered_spec_v1.json`** or `discovery_checks_v1.json`. They are sealed and/or frozen. Phase 2 gets a new file.
- **No new dependency beyond `hypothesis`, and that dev-only.** The referee core's numpy/scipy/pandas footprint is a feature.
- **No LLM in the referee loop.** The writer/controller results (78 vs PySR's 152; 173 vs 174) say the LLM is not where the gain is.
- **Never touch the holdout registry, rename a slice, or reset burned state** to make a candidate pass (§1.2).
- **Do not delete the archive in Phase 7.** Move it.
- **Do not put this plan's defaults into force** on the strength of the plan. §1.5.

---

## Assumptions and things this audit could not verify

- The Phase 0 schema's `artifact` path must be filled from the file actually on disk; the exact refined-route result filename was not confirmed, and AGENTS.md §1.4 forbids naming a document not verified in the workspace.
- Phase 5's ≤ 150 MB clone target assumes large artifacts can move to LFS or out-of-tree release assets; if `target/` is a build cache rather than committed content, the target is easier, not harder.
- Phase 2's feasibility is genuinely uncertain (M-48). Treat the forecast as a risk, not a prediction.
- Nothing was modified to produce this document, and no test, build or benchmark was run for it.

---

*End of plan.*
