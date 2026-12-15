# APEDP-OMEGA — R4 search cartography and computational memory roadmap

Status: experimental, development-only. Historical R4 implementation baseline: fd9178feb55c4c18bd42c68e98f1758da7645295. Current reviewed stage baseline: e99d561a6fd97794f37aff9171ea293e47e58dcc (2026-12-14, before this documentation commit). This is a working roadmap, not a certification or claim of scientific superiority. The numbering below consolidates the R4 work discussed so far; future subdivisions are proposed planning identifiers.

## Governance and sequencing

- PR #87 was consolidated with #88 and #89 into stage at 5ad5bb2. Use the single draft PR #90 (stage to master); no master merge until mandatory gates pass. Never merge execution-only branches.
- Address correctness and integrity defects before dependent work advances. A limitation blocks only the work that consumes the affected capability, or its release/certification. Independently testable development-only work may proceed under the dependency policy below. Do not equate code, local tests or partial CI with scientific validation.
- APEDP-X remains an independent referee. No proposer may promote truth, alter thresholds, access frozen holdouts for rescue, or weaken abstention, forward tests or replication.
- Do not change frozen files or bypass governance. Any canonical-spec signature mismatch requires registered trustee re-signing; verify current state separately.
- Retain strict generated-artifact drift checks. The earlier temporary CI exception was removed.
- Preserve historical evidence; do not silently rewrite, discard or reclassify it as authenticated.
- External independent review cannot be self-certified.

## R4 roadmap

| ID | Deliverable | Current status | Completion evidence |
|---|---|---|---|
| R4.1 | Audited search cartography | Implemented, regression verification incomplete | Valid trace maps lifecycle; invalid traces rejected; unknown coverage stays unknown |
| R4.2 | Counterfactual diagnostic planning | Implemented, verification incomplete | Diagnostic proposals remain UNTESTED; no causal claims or invented gains |
| R4.3 | Numerical conditioning comparisons | Implemented, verification incomplete | Equal data, rank-deficiency controls, finite residuals, extreme scale tests |
| R4.4 | Representation comparisons | Implemented, verification incomplete | Equal-width bases, disjoint development partitions, near-duplicate/group/time checks, no winner promotion |
| R4.5.1 | Diagnostic receipts | Implemented, verification incomplete | Canonical hashes, strict schema, explicit unverified provenance |
| R4.5.2 | Transactional persistent memory | Implemented, verification incomplete | Atomic append, duplicates, batch rollback, concurrency tests |
| R4.5.3 | Authenticated history and resource hardening | INCOMPLETE — infrastructure track | All subgates below resolved or explicitly externally blocked; no silent waiver |
| R4.5.4 | Automatic dataset fingerprint and measured costs | READY_DEVELOPMENT (no authenticated storage dependency) | Canonical dataset identity, measured CPU/wall/memory, provenance, no caller-asserted measurements presented as verified |
| R4.5.5 | Context fingerprinting | READY_DEVELOPMENT (pure metadata; bind R4.5.4 identity before integration) | Bind representation, units, noise, domain, split, configuration and source revision; collision and missing-metadata controls |
| R4.5.6 | Cross-domain transfer | READY_DEVELOPMENT (synthetic in-memory evidence only) | Frozen unseen development families, negative transfer controls, independent evidence |
| R4.5.7 | Evidence-backed strategy retrieval | READY_DEVELOPMENT (untrusted explicit inputs; authenticated retrieval blocked) | Retrieve competing strategies with uncertainty, abstain on unsupported context; never bypass referee |
| R4.5.8 | Adversarial and independent validation | DEVELOPMENT_OPEN; certification blocked | Independent review, reproducible benchmarks, leakage and tampering traps |
| R4.6 (proposed) | Integrated cartography evaluation | DEVELOPMENT_OPEN; integrated acceptance blocked | Controlled equal-budget comparisons and independent frozen evaluation; report failures and uncertainty |

## R4.5.3 detailed remaining gates

| ID | Limitation | Required implementation / acceptance test |
|---|---|---|
| R4.5.3-A | Incomplete CI | Complete exact-head Python 3.10/3.11/3.12, mutation, focused MOSAIC-X and all required checks; inspect failures, repair without baseline relaxation |
| B | Resource bounds | Test depth 24, 4096 nodes, 16 KiB encoded records, 1024-bit integers, 256-character group IDs, cycles, Unicode expansion, oversized stored bodies and infinite iterators. Benchmark limits; caller allocations and blocking iterators remain outside in-process guarantees. Use isolated execution for hostile inputs. |
| C | Canonical compatibility | Compare historical valid receipt encodings and hashes against old serializer; test actual archives, not just one fixture. Reject unsupported records without rewriting. |
| D | Legacy quarantine | Verify read-only inventory, malformed/oversized rows, missing files, unchanged database bytes. Add explicit schema registry and database-level corruption reporting. Hash-match/schema-rejected is not authenticated legacy provenance. |
| E | Schema tampering | Validate table definitions, constraints, types, indexes and metadata; reject version downgrade, missing state, unexpected schema and coordinated manipulation. Local metadata cannot authenticate itself. |
| F | Migration authentication | Verify authority-sourced keyed checkpoint, ledger binding, unknown/revoked keys, wrong MAC, wrong checkpoint and unchanged evidence on failure. Current API is backward incompatible. |
| G | Replay and freshness | Design single-use migration permits bound to ledger, destination identity, checkpoint, operation ID and key policy. Independent authority must atomically reserve/consume permits; test stale, replayed and concurrent permits. Signed checkpoints alone are not permits. |
| H | Cross-system recovery | Define durable PREPARED/COMMITTED/ABORTED or equivalent state machine, idempotent retries and reconciliation. Test failures between authority reservation, SQLite commit and authority acknowledgement. Do not claim distributed atomicity without proof. |
| I | Crash recovery | Subprocess termination during append/migration and before/after commit; reopen and verify exact old or new history, no partial batch. Document filesystem/SQLite durability assumptions. |
| J | Concurrency | Execute concurrent writers, duplicate inserts, readers, anchor rotation and competing migration tests. Verify snapshot isolation, CAS failures and bounded lock handling. |
| K | Scalable history | Current full audit per append is O(n), repeated single inserts O(n²); batches amortize but do not remove quadratic growth. Benchmark scaling; authenticated indexes/Merkle structures may improve proofs but cannot detect arbitrary unaudited body changes alone. Preserve full verification semantics. |
| L | Producer-validator integration | Generate receipts from actual conditioning and representation producers across normal, unresolved, rank-deficient, noisy and extreme inputs. Verify schema compatibility and finite metrics. |
| M | Measured resource cost | Benchmark CPU, wall time, peak memory, disk and scaling with reproducible environment, seeds, sample sizes and uncertainty. No unmeasured speedup claims. |
| N | Production trust | Provision independent monotonic authority, protected keys, revocation, rotation, backup and recovery. Caller-provided authority/keyring is not independent by itself. Local HMAC cannot prevent coordinated rollback of all stores. External deployment blocker. |
| O | Independent review | Cold reviewer validates threat model, tests, migration semantics and scientific separation. Record review and unresolved findings. External blocker. |
| P | Integration | Consolidation into stage is implemented at 5ad5bb2; subsequent repairs restored frozen files and strict checks. Complete exact-head CI and independent review of PR #90. No master direct merge. |

## Existing implementation evidence

Modules: apedp_dyn/discovery_l2/search_cartography.py, counterfactual_conditioning.py, counterfactual_representation.py, counterfactual_memory.py and corresponding tests. Important commits: 1e03d06 (cartography), 2e208a8 (diagnostics), eaf275d (conditioning), 4231fbf (representations), 5126fdc (receipts), c1d8798 (SQLite), 6ecc82b (history), 90f5d3f (batch append), 38fdef2 (restore strict audit gate), a1d45b9 (structural bounds), 8fcd650 (structural tests), 9e7a070 (quarantine), 8e786e5 (quarantine tests), fe4a106 (downgrade detection), 98b1904 (authority-backed migration), fd9178f (migration tests).

Last observed CI run 48935852214 on fd9178f: five passed gates (Python quality, referee isolation, Lean core, research regressions, governance); three running (Rust, wheel, generated audit); Python regression suites not yet observed. Four preceding runs cancelled. This is a historical observation, not current live status. Avoid rapid commits that cancel verification. A documentation commit may also trigger cancellation; inspect the replacement run.

## Dependencies outside R4

R0: resolve PR and baseline CI. R1: distinguish 600 historical saved-pool replays from 600 full current-search reruns; require complete trace evidence. R2: controlled MOSAIC-X four-arm experiment. R3: typed representation compiler. R5: residual mechanism tomography. R6: operator invention. R7: identifiability geometry. R8: experiment compiler. R9: mathematical inheritance. R10: proof-carrying transformations. R11: recursive search invention. R12: bounded impossibility certificates. R13: competitive evaluation. R14: external replication. These are roadmap goals, not verified completed capabilities.

## Exit criteria and reporting

For each gate record exact commit, commands, CI run, actual outcomes, negative controls, resource measurements, remaining limitations and reviewer identity where applicable. Distinguish IMPLEMENTED_UNVERIFIED, VERIFIED_DEVELOPMENT, BLOCKED_EXTERNAL and COMPLETE. Independent development of R4.5.4 and later milestones is permitted; integration that consumes authenticated memory remains blocked until its applicable R4.5.3 requirements pass. External blockers must be reported, not silently waived. Scientific superiority requires independent frozen-family comparisons and replication, not this roadmap.


## 2026-12-14 consolidated implementation and verification register

This section supersedes earlier branch and CI status descriptions. Historical observations above are retained for auditability. The project is experimental, not a certified discovery system.

### Completed implementation work (not all independently verified)

| Area | Implementation and evidence | Status |
|---|---|---|
| Search trace P0-B | Version 4 opt-in lifecycle trace, phase-aware exact/contrast reads, candidate fingerprints, digest and size checks, UNKNOWN for unsupported pre-generation causes | Implemented; complete 600-case runs not established |
| Historical replay | Saved candidate-pool replay separated from current-search reruns; missing-pool fixture corrected at 2ac64a8 | Implemented; full evaluation pending |
| Discriminating design | Categorical and batch experiment design, sequential session, feasibility checks | Experimental; budget enforcement and independent evaluation pending |
| R4.1–R4.4 | Audited cartography, diagnostic grouping, scaled conditioning, equal-width representation comparisons, exact/near-duplicate/group/time partition checks, stable RMS | Implemented; not scientific superiority |
| R4.5.1–R4.5.3 | Strict receipt schemas, canonical SHA256, SQLite atomic batch append, ordered checkpoints, HMAC, key rotation/revocation, external anchor CAS, monotonic authority protocol, bounded decoding, read-only legacy inventory, authenticated migration | Implemented components; acceptance gates A–P above remain open or partial |
| Stage consolidation | 5ad5bb2 combines PRs 87/88/89 and preserves stage work | Implemented; PR 90 draft |
| Frozen files | 9c8e206 restores main_search, contrast_confirmation, default_route and composed proposer; experimental traced copies separate | Reviewer reports 466/466 pins across 36 plans and 545 guard tests passed, 6 skipped |
| CI safeguards | 8fc64e3 restores D-15 install rule and prevents cancellation of stage/master runs under D-43 | Implemented |
| Type baseline | 6e12637, 9fd42e9, 1fc7630, 7d0c24e; lab and wrapper annotations/narrowing | Reviewer reports apedp_dyn 23/25, apedp 880/897, referee 0/0; no baseline increase |
| Rust lab kernel | d0fe47f adds locked workspace build and NumPy parity gate | Implemented; full matrix pending |
| Geometric evidence | 12f0f48 documents archive provenance, hashes and limitations; inventories and census corrected | Developer evidence only |
| Facade imports | d98f68e corrects nested src-layout naming and relative import resolution | Reviewer reports 126/126 focused tests passed |
| Installed QEC distribution | 6cd5c6d adds non-editable install and isolated import outside checkout, checks distribution path and exports | GitHub CI step passed on Linux Python 3.10/3.11/3.12 |
| Matrix failure isolation | e99d561 sets fail-fast false for Python regression matrix | Implemented; exact-head verification pending |

### Verification snapshot

Reviewer-reported local suite on 12f0f48: 9,375 passed, 201 skipped, 1 expected failure, 3 failures (two facade tests subsequently corrected, one pinned Rust download blocked). Not a complete passing run on the latest head. Reviewer reported 37/37 mutants killed on the earlier revision. No independent reproduction of those local counts by this document's author.

GitHub run 49211937044 on 6cd5c6d, observed at documentation time:

| Job | Status |
|---|---|
| Referee core in isolation (numpy, scipy, pandas only) | success |
| Python quality | success |
| build-kernel-wheel | success |
| Research model regressions | success |
| Generated audit artefacts match the tree | success |
| Rust quality | success |
| Governance manifest covers the spec pin | success |
| Machine-checked Lean core (kernel axiom audit) | success |
| mutation-battery | cancelled |
| test (3.11) | cancelled |
| test (3.10) | cancelled |
| test (3.12) | cancelled |
| Everything except the trustees' signature | failure |
| build | cancelled |
| deploy | cancelled |
| publish-kernel-wheel | cancelled |

Exact reviewed head e99d561 workflows at documentation time:

| Workflow | Run | Status |
|---|---|---|
| Cross-Platform Native Wheels | 49212780858 | in_progress |
| Workflow files are valid | 49212780835 | success |
| CodeQL | 49212780843 | in_progress |
| Figure 12 drift | 49212780838 | success |
| APEDP CI/CD | 49212780841 | in_progress |
| Docker image builds | 49212780802 | success |
| APEDP CI/CD | 49212774199 | pending |
| QEC discovery duel | 49212774161 | in_progress |
| Workflow files are valid | 49212774416 | success |
| CodeQL | 49212774225 | in_progress |

Governance CI success is conditional on the existing recorded CI-only override; the canonical manifest remains stale pending registered trustee signatures. Runtime governance must not be bypassed.

### Remaining engineering and scientific limitations

| ID | Outstanding requirement | Acceptance evidence |
|---|---|---|
| R0-A | Full exact-head regression matrix | All supported Python jobs complete, failures repaired, skips justified; no baseline increase |
| R0-B | Matrix isolation verification | Workflow lint and actual independent completion; failures still fail aggregate |
| R0-C | Package namespace collisions and nested roots | Explicit ambiguous-name detection, configuration-aware roots, negative tests; avoid silently merging unrelated import sites |
| R0-D | Cross-platform QEC distribution | Isolated installed wheel checks on supported platforms, not just source imports |
| R0-E | Governance signatures | Registered trustees re-sign canonical manifest; remove CI-only exception when authorized; canonical governance test passes |
| R0-F | Independent review | Cold reviewer verifies frozen pins, changes, evidence and all mandatory gates |
| R1 | Full trace and replay | Separate 600 historical saved pools and 600 current-search reruns; complete identity/digest checks, missing pools reported, no conflation |
| R2 | MOSAIC-X controlled experiment | Four-arm equal-budget evaluation, frozen protocol, negative controls, independent review |
| R3 | Typed representation compiler | Typed transformations, domain/unit constraints, invertibility or explicit loss, equivalence and unseen-family tests |
| R4 | Search cartography and memory | Develop pure fingerprint, context and transfer diagnostics independently; require applicable R4.5.3 A–P before authenticated integration or release |
| R5 | Residual mechanism tomography | Competing residual mechanisms, noise/misspecification controls, unseen validation |
| R6 | Operator invention | Discover reusable operators beyond supplied libraries, compare acquisition cost and transfer on unseen families |
| R7 | Identifiability geometry | Distinguish observational equivalence, uncertainty, non-identifiability and intervention requirements |
| R8 | Experiment compiler | Calibrated likelihoods, actual CPU/wall/memory/energy costs where measurable, enforce budgets, secure bounded adapters and authenticated provenance |
| R9 | Mathematical inheritance | Cross-domain transfer with negative-transfer controls and independent held-out families |
| R10 | Proof-carrying transformations | Lean/SMT verification where applicable; separate formal proof from empirical evidence |
| R11 | Recursive search invention | Synthesize search strategies under fixed budgets; never modify referee, acceptance thresholds or sealed benchmarks |
| R12 | Discovery boundaries | Bounded impossibility certificates with explicit assumptions; no universal claims from failed searches |
| R13 | Competitive evaluation | Fair equal-budget comparisons with PySR, SINDy, AI Feynman and tool-augmented LLMs where applicable; report uncertainty, failure and resource costs |
| R14 | External replication | Independent implementation/reproduction, frozen unseen families, negative controls and public evidence where permitted |

Geometric archive limitations: eight of ten laws are in the proposer's feature library; baseline cannot represent signed laws, is unregularised and evaluated at a larger scale than fitted; one seed; exact-equality tie rule. Independent preregistered replication with stronger baselines, multiple seeds and unseen families is outstanding. No claim of superiority is warranted.

The historical assessment was that R4.5.3 gates A–P were incomplete. See the later evidence entries and current dependency policy for updates. R4.5.3 is not certified: real archives, independent trust/fencing, owner adoption, exact-head integration and cold review remain required. Independent experimental research is no longer globally blocked. No external authority or trustee action is claimed.

### Next execution order (dependency-scoped)

1. In parallel by workstream, repair actual CI failures and develop independent, opt-in mathematical diagnostics. Consolidate changes on the existing corrective branch; avoid unnecessary cancellation.
2. Finish applicable R4.5.3 engineering gates and package/platform checks; track production authority, real archives, fencing, owner adoption and cold review separately.
3. Prioritize pure R4.5.4/R4.5.5 identity primitives, R7 exact identifiability, R5 residual mechanisms, R6 operator proposals and R10 proof-carrying transformations. Progress each only when its own direct development dependencies are met.
4. Integrated retrieval, live memory use, promotion, preregistration/result certification and release remain subject to all applicable integrity, exact-head CI, owner and independent-review requirements. Maintain single PR #90 and no master merge without owner approval.

Links: https://github.com/psalmprax/science/pull/90 ; https://github.com/psalmprax/science/actions/runs/49211937044 . This documentation update does not itself execute tests or certify the baseline.


### Exact-head verification update — 2026-12-14

GitHub reports all ten returned push/PR workflows successful on `800f70f3b681f2ea7592ac0edfd5bc8b76158609`. APEDP runs [49214021045](https://github.com/psalmprax/science/actions/runs/49214021045) and [49214025669](https://github.com/psalmprax/science/actions/runs/49214025669) both report Python 3.10/3.11/3.12 regression jobs, mutation battery, quality, Lean, referee isolation, research regressions, generated artifacts and aggregate success. Build/deploy/publish jobs were skipped. Governance success remains conditional on the CI-only override. R0-A and the CI portion of R4.5.3-A are verified for that historical exact head, not for any subsequent commit. R0-B successful independent matrix completion is observed; deliberately failing a leg to validate failure isolation has not been independently demonstrated. R0-C duplicate dotted-name detection and three negative regression cases are implemented in this update; configured import roots, namespace semantics and exact-head test execution remain open. R0-E/F, the other R4.5.3 acceptance gates, and independent replication remain unresolved. Keep PR #90 draft; no new research expansion or master merge. No frozen file, threshold, referee, or governance policy is changed by this update.


### R4.5.3-E corrective branch — 2026-12-14

Baseline `e935dc6e00440b963dc3b54f5c1ed96b06579d41` is undergoing full CI; eight of ten workflow runs had passed at branch preparation, including QEC and cross-platform native wheels. Do not equate that with full baseline verification. A separate corrective revision integrates the previously prototyped v0/v1 receipt-store schema allowlist, checks chain state cardinality/type and DML rowcounts, and validates schema on initialization, append, snapshot reads and authenticated anchor advancement. Regression cases cover unexpected DDL, malformed legacy constraints and invalid state metadata; rollback fault injection remains in place. R4.5.3-E is IMPLEMENTED_UNVERIFIED on this branch, not complete: actual archived schema compatibility, quarantine and separate anchor-store validation, independent cold review and coordinated rollback protection remain open. R4.5.3-G/H migration freshness and recovery are still design-only. Do not merge until branch and integration checks pass; no changes to frozen scientific files, referee or governance.


### R4.5.3-E/I local verification — 2026-12-14

On corrective commit d34dfbf, the exact two Git blobs were recovered locally, verified against SHA-1 blob IDs 5bd990464d1058c7f696cce8c700c7e4d8b12576 and 270fb282d1425654bbb96cc9969ebf958728f04b, then the targeted memory regression file passed 46/46 on Python 3.13.5 / SQLite 3.46.1. Hosted Python quality caught a single I001 import-block error; the corrected revision also guards the separate anchor database, prevents inadvertent recreation of existing stores, bounds anchor reads and rejects duplicate JSON keys. Updated focused suite: 58/58 local tests passed, including four real subprocess exits before/after append and legacy migration commit, which recover exact old or new logical history. No full repository checkout or full local regression suite was available. These results strengthen R4.5.3-B/E/I/J locally but do not complete archive compatibility, comprehensive crash/concurrency, migration authorization freshness, cross-system recovery, independent trust or review. Stage remains separate until the corrective branch's checks pass. No governance or scientific gates changed.


### R4.5.3 integration and further correction — 2026-12-14

Stage baseline e935dc6: all ten reported push/PR workflow runs passed. Corrective head 393cbf5: all four push workflows passed, including APEDP run 49295124969 with Python 3.10/3.11/3.12, mutation battery and aggregate gate. Stage was fast-forwarded to that exact tested commit; new stage/PR checks are required. The next corrective revision adds full-snapshot prefix reconciliation, nonfinite decoding and structural checks before numeric report validation, and producer-to-receipt integration controls for five development cases. R4.5.3-B/J/L remain partial pending exact-head execution and additional acceptance evidence. Local crash tests do not imply distributed atomicity. G/H migration freshness and recovery, archive compatibility, measured scaling, independent authority and cold review remain open; no R4.5.4 advancement or master merge. Governance remains conditional on the owner-authorized CI-only exception.


### R4.5.3-F/G/H implementation proposal — 2026-12-14

The existing corrective branch now contains an experimental v0→v2 migration interface, with signed destination/ledger/checkpoint/operation/key/expiry binding, authority reservation/confirmation protocol, atomic permanent migration marker, and v2 reopen requiring confirmation. The new API is `MigrationAuthorization` plus `migrate_legacy_memory`; reconciliation after durable v2 commit is `CounterfactualMemory(path, migration=authorization)`. Checkpoint-only legacy migration is rejected in the proposal. Existing v1 stores remain readable but are not retroactively authenticated. Tests use actual receipt stores and a local durable authority fixture, including four subprocess crash boundaries, invalid permits, replay after restoring destination bytes, wrong enrollment, marker/history tampering and concurrent reservation. Exact-head tests are required before adoption; the local fixture is not an independent monotonic authority. A v0 destination with an uncertain reservation is not automatically retried or aborted. Production fencing, authenticated enrollment/transport, trustworthy clock, key protection, authority-side atomic current-checkpoint verification, existing archive compatibility and independent review remain open; v2 also adds full-history checks per transaction and requires scaling measurements. No R4.5.4 advancement or master merge. This is a proposed change on the existing corrective branch, not a claim that the old stage migration path has been replaced.

Added stale-authority checkpoint and lost-reservation acknowledgement controls to the same proposed migration revision; post-expiry reconciliation of a reserved committed operation is tested. Hosted results remain pending.


### R4.5.3-B/C/D/K/M — local evidence and corrective revision (2026-12-14)

Exact 6b258e2 source was locally recovered and verified against Git blob 1fa727cdb4b3b82fa491d35aa68b3d4bb840e31e. All 21 selected migration tests passed, including four actual subprocess termination boundaries. The next candidate memory blob 031bc20e57222a94fb845cab5659befbafd1b56b passed 31 selected local tests. Added a version-aware quarantine schema registry, explicit database-level unreadability errors, SQL-side bounds on selected values, and transaction-local reuse of full audited state. Historical source-derived compatibility: both original serializers (5126fdc, c1d8798; verified blob hashes in decision memory) matched the current encoder on 128 seeded valid reports, the old SQLite writer's 128 rows migrated without body/hash changes, and one unsupported older record was rejected without rewriting. Golden corpus pinned in tests. Real retained archives still needed for C. K/M development benchmark for 256 v2 single appends: 66048→33152 receipt verifications (one full audit instead of two) and 7.200732→3.322734 wall seconds; batch-64: 1032→644 verifications and 0.110217→0.069341 wall seconds, comparing exact 6b258e2 to intermediate audit-reuse-only blob. Single runs, not a replicated performance claim, and timing predates final quarantine SQL changes. Whole-process RSS ~105100 KiB, destination file 217088 bytes; CPU timings in decision memory. Full audit remains O(n), repeated single append O(n²); no weakening to achieve speed. Hostile-input process isolation, real archive validation, wider concurrency and replicated resource measurements, independent production authority/fencing, owner adoption and cold review remain open. No R4.5.4 advancement or master merge. Stage remains on its previously integrated baseline pending exact-head checks.

CI correction: 821cbb3 failed Python quality at RUF015 in the quarantine inventory test; the regression matrix was skipped. The corrective revision explicitly verifies complete inventory cardinality and status. No lint suppression or policy relaxation; exact-head rerun required.


### R4.5.3-J/K/M repeated local evidence and CI repair — 2026-12-14

On exact 2695973 memory blob 031bc20e57222a94fb845cab5659befbafd1b56b, repeated twelve fresh-process measurements (three per cell) and three multiprocess trials. Median v2 append wall times: 128 individual 0.924996 s vs batch-64 0.017648 s; 256 individual 3.250579 s vs batch-64 0.063147 s. Exact receipt verification counts 8384/194 and 33152/644, respectively. All histories and checkpoints checked. Three trials each accepted one of two competing migrations and one of two anchor CAS publications; three concurrent writers inserted exactly 24 unique new receipts, two readers validated 32 snapshots per trial. All final histories contained 25 receipts including the original. Same-host local authority fixture, not independent trust; raw resource ranges in decision memory. Fixed-size batches retain quadratic cumulative audit cost. 2695973 CI failed on two S608 constant-query assembly findings after the test lint was fixed; Python regressions skipped. The new revision uses fixed SQL literals with exact local before/after equality; locally compiled and 31/31 focused tests passed, 128/128 source-derived historical receipts matched and migrated. New exact-head hosted verification pending. Wider adversarial workloads, production fencing/authority, real historical archives, owner adoption and independent review remain open; no R4.5.4 advancement or master merge.


### R4.5.3-B/D — opt-in immutable snapshot isolation proposal (2026-12-14)

Prepared locally verified Linux-only isolation module and 32 focused tests on top of ce0b2f3. It replaces path-based inspection in the development probe with an immutable byte interface, private temporary snapshot, fixed interpreter and explicit CPU/address-space/file/descriptor/core/wall limits. No caller path or command is passed to the worker. Row limits, file-backed bounded response reads and strict duplicate-key/count/boolean validation prevent partial inventory publication; valid offline snapshots at the row cap succeed. All 32 new tests, 31 selected existing memory tests and five existing actual-producer round-trip tests passed locally (68 total); exact source/test blob hashes and constraints are in decision memory. This is not a production sandbox, live-copy validator or authenticated evidence source. A consistent offline snapshot is a caller prerequisite; OS-native compromise, aggregate concurrent load, protected deployment, platform parity and independent review remain open. No default scientific route or referee change. Candidate not placed in stage; prior exact-head CI must finish before moving the corrective branch, avoiding cancellation of active regressions.


### R4.5.3-H/J — reservation lock separation proposal (2026-12-14)

Previous implementation held a destination write lock across external reservation. An exclusive-lock negative control reproduced SQLite lock failure. Candidate performs a complete read-only preflight transaction, ends it before calling the authority, and re-audits under BEGIN IMMEDIATE before migration writes. Ordinary path identity changes are rejected with best-effort device/inode checks; changed schema/history or missing/replaced file leaves the operation uncertain, with no automatic abort or reuse. All 73 focused tests passed (including 32 isolation, 36 memory/migration, five actual-producer cases); three repeated multiprocess trials passed with 96 validated reader snapshots. Full audits and atomic marker retained. One-off migration now does two precommit full scans; production fencing, malicious filesystem races, independent monotonic authority, real archives and cold review remain outside this result. See decision memory for exact blob and negative control. No scientific defaults changed; candidate not yet adopted.


### R4.5.3-K — combined authenticated prefix audit (2026-12-14)

The proposed revision combines the original signed migration prefix and requested external checkpoint in a single full-snapshot audit for v2 prefix verification and anchor advancement. Exact nine-receipt instrumentation confirms one verification per receipt rather than two scans; six tampering/future-prefix controls reject invalid histories without writing. 80 selected local tests passed. Decision memory records the conditional linear full-body-read lower bound under arbitrary local body corruption, which explains why retaining full detection while claiming sublinear verification from a cached local root is unsound. Full hosted verification and independent adoption remain pending; repeated append cost and external protected storage remain open.


### R4.5.3-F/H/J — strict authority acknowledgement (2026-12-14)

Both anchor publication helpers now require exact boolean True and detach canonical read/CAS envelopes. The 12 new controls reproduced eight failures on da74f17 and all passed after the correction; 92 selected local tests passed overall. This cannot establish that an external authority actually persisted a change. Independent production trust and lost-ack reconciliation remain open. No default scientific route or frozen change.


### R4.5.3-H/J — post-confirmation destination audit (2026-12-14)

The v2 constructor now audits the destination both before and after authority confirmation, with best-effort file identity checks and no SQLite transaction spanning the authority call. Five negative controls previously returned a handle despite corruption, altered marker/schema, replacement or removal; all reject after correction, without undoing a committed authority state or writing over damaged evidence. A valid concurrent append remains accepted. All 98 selected local tests passed. One extra full audit per migrated open is deliberate; independent fencing, external recovery and exact-head CI remain pending.


### R4.5.3-H — read-only lost-ack observation (2026-12-14)

Added opt-in signed anchor observation after an uncertain acknowledgement. Both envelopes and local history are authenticated/validated in a single snapshot, without retrying or writing. Exact/same/later/earlier observations describe state, not operation outcome. 15 added controls and 113 selected local tests passed, including mandatory migration-prefix enforcement and verification-policy rejection before authority access. Durable operation identity, production fencing, independent monotonic authority and migration abort/reconciliation policy remain open. No default scientific route change.


## Owner-directed dependency-scoped programme — 2026-12-14

The owner approved addressing the R4.5.3 serial bottleneck. This policy supersedes earlier historical statements that *all* new research waits for memory hardening; it does not supersede AGENTS.md, frozen thresholds, referee separation, holdout restrictions, review requirements, or release checks. The technical stage baseline 393cbf5 passed its ten workflows. The later memory corrective head 7fe4ac8 failed lint and generated-artifact drift (run 49376830551); do not integrate it on the basis of prior local tests.

| Track | Independent development now | Direct integration/certification dependencies |
|---|---|---|
| A — Infrastructure | R0, R4.5.3 local fixes, scaling, resource controls | Exact-head CI; real archives, external trust/fencing, owner adoption and cold review for authenticated migration; trustee signatures as required |
| B — Mathematical discovery | R3 typed algebra, R5 residual diagnostics, R6 bounded operator proposals, R7 exact linear identifiability | Each consumer requires the relevant typed semantics, valid data splits and correctness controls; no default proposer or referee adoption |
| C — Recursive intelligence | R4.5.4/5 pure identity/context primitives, R4.5.6/7 in-memory synthetic evidence, R8 experimental planning, R9/11 isolated research | Authenticated memory only when that consumer actually needs it; measured cost, budget and leakage checks for relevant runs; no unsupervised route changes |
| D — Scientific verification | R10 bounded exact certificates, R12 conditional impossibility checks, R13 baseline harnesses | Independent cold review before freezing/recording results; R13/14 fair unseen evaluation and independent replication before superiority claims |

A critical correctness defect blocks its consumers; a security issue blocks affected functionality and release; a performance issue is measured against its workload; an unavailable external dependency stays BLOCKED_EXTERNAL without waiving it. Development-only evidence may not be relabelled authenticated or independent. Keep one integration path, stage before master, no holdout access, no default changes. CI failure blocks integration, not the preparation or local testing of independent candidates. Each new component records its actual dependencies, limits, controls and evidence.

### R7.1 exact linear identifiability — first independent development component

Experimental module `apedp_dyn/discovery_l2/identifiability_geometry.py` computes exact rational rank and a nullspace basis of a bounded integer design for noiseless y=A theta. A coordinate or linear functional is identifiable precisely when it annihilates the nullspace. No dependency on counterfactual memory, production trust, held-out data or referee. Proposed prediction before the development controls: exact rank, known confounding direction, invariant kernel under invertible row operations/redundant rows, and rejection of malformed inputs. Locally 27/27 tests passed, including a large nearly singular integer matrix and eight known-rank constructions. These are development controls, not frozen or independent scientific experiments. Limits: at most 32 rows, 16 columns and 32-bit integer magnitude; no noisy, nonlinear, practical, global, causal or intervention identifiability claim. Next: certified rank witnesses and typed symbolic/nonlinear local geometry; separate cold review before a preregistered result. No scientific route changes.


### R7.1 — exact rational inputs and checkable rank certificates (2026-12-14)

Corrected two limitations of the initial integer-only solver: exact Fraction inputs (32-bit numerator and denominator) and explicit rank witnesses. The solver retains original pivot row indices; a separate verifier proves the lower rank bound with a nonzero rank-sized minor using fraction-free Bareiss elimination, and the upper bound with a complete kernel whose free-coordinate block is identity. Reject malformed, oversized, dependent or incorrect certificates and certificates for altered designs. Integer compatibility preserved. 43/43 local unit cases and 242/242 seeded SymPy comparisons (80 integer, 80 rational, 80 factorized rational, two maximum 32x16 rational matrices) passed; all certificates verified. The exact mathematical scope is still bounded fixed noiseless rational linear designs, not physical validity, noisy/nonlinear/practical identifiability, or universal scientific proof. This is development-only, not independent review. Next research can use verified linear certificates; nonlinear geometry and intervention planning are distinct work items, not universal infrastructure dependencies. Generated module register captured byte-for-byte from actual generator stdout in hosted job 151984080891: 566 modules, 516 referenced, 50 unreferenced; ceiling and list unchanged. No new module added by this revision. Preserve prior running regression jobs before advancing branch; no hand edit of report, no relaxed gate.


### R7.2 — bounded minimum-cost rank extension (development)

Independent next capability: project supplied candidate measurement rows onto the exact unresolved parameter nullspace. Independent projected rows form a linear matroid, so the cost-ordered greedy basis prefix maximizes attainable exact rank under a nonnegative stated budget and minimizes stated additive cost at that rank. Ties use candidate index; no unlisted measurements invented. Report original, attainable and planned ranks, selected indices, stated cost and remaining nullity; a candidate pool can fail to resolve all dimensions. 13 new unit controls; 56/56 combined R7 unit tests. Predicted before reference run: exhaustive subset enumeration agrees on max affordable rank and min cost. All 120 seeded rational design instances matched SymPy exhaustive enumeration (5,007 subsets) including confounded designs, redundant measurements, zero budget and partial rank. 242/242 exact rational rank/certificate comparisons rerun on final source. Conditions: bounded fixed noiseless linear design, up to 32 candidate rows, positive additive integer costs, freely combinable independently feasible measurements. Costs and feasibility supplied by caller, not measured or authenticated; no noisy, nonlinear, global, physical intervention or scientific validity claim. Future general experiment compiler needs these separate capabilities. Development evidence, not independent review or release. No new module or register change.


Hosted 3.10/3.11 regression follow-up for 59ee83a: 862 passed, 10 skipped, two failures each (generated-register drift and the orphan-module detector requiring full file paths in DOCUMENTATION.md). Both fixes included in the successor candidate: exact actual generator output plus explicit full-path links for the two new modules. No gate relaxation. Other matrix legs and mutation tracked separately.


### R7.2 — zero-cost observations and independent-algorithm optimality verification

Previous 59ee83a all three Python legs ended with the same two known register drift and orphan-module failures (862 passed, 10 skipped, two failures each). Corrective f90de69 (actual generated register and full-path links) was fast-forwarded on the existing corrective branch for fresh hosted CI. The next local candidate removes the unnecessary exclusion of zero-cost rows and adds verify_rank_extension: independently recompute exact integer rank using gcd-reduced cross-multiplication on original augmented designs, and derive the minimum cost of every rank increment from cost-prefix ranks. Verify selected indices, independence, stated cost, budget and optimality, accepting equal-cost optimal alternatives. No call to the producing solver. 71/71 unit cases passed, including 15 new controls; 242/242 exact rational rank/certificate comparisons repeated on the final source; 160/160 exhaustive optimization and verifier reference cases covering 4,972 subsets, including free observations. Four maximum-dimensional known-optimum cases (32 original rows, 32 candidates, 16 columns) matched exact rank and cost. This resolves the identified limitations within bounded, additive, freely combinable exact linear measurement design, not all mathematical experiment selection. Noise, nonlinear/local versus global identifiability, physical constraints, non-additive costs and mutually exclusive measurements remain separate research work. No known unresolved defect within tested scope, not proof of absence of bugs. Independent review, hosted CI and external production requirements remain separately tracked. No additional module or default-route change.


### R7.3 — constrained exact experiment selection (development, 2026-12-14)

The preceding exact R7.2 source and tests were hash-matched and 71/71 rerun before advancing. No new correctness defect identified within that bounded additive/free-combination model. R7.3 supports pairwise incompatible measurements and one shared setup group per measurement, with nonnegative integer marginal and one-time activation costs. Greedy is not guaranteed under these constraints. An exact finite search over independent feasible subsets in the unresolved kernel maximizes affordable rank, then minimizes cost, row count and lexicographic indices. Deleting a dependent row cannot increase these monotone costs or create conflicts. A separate verifier exhausts all conflict-free subsets using integer rank on original designs, including redundant subsets, without calling the producer. 94/94 combined unit cases passed (23 added); 120/120 seeded SymPy references agreed on the complete objective and achievable rank across 3,392 possible subsets, 1,822 feasible. Maximum-size structured check (32 existing rows, 16 parameters, 10 candidates, 5 setup groups) attained rank 10 at stated budget/cost 6, unconstrained-by-budget feasible rank 16. Engineering cap of ten candidates (1,024 subsets) is explicit and fail-closed; general constrained optimization is combinatorial and not implemented. Physical feasibility, multi-group activations, nonlinear/noisy inference, and authenticated costs are not asserted. Same-developer local tests only; hosted CI and external review separate. Candidate stored without interrupting active f90de69 regression.


### R7.3 — bounded resource-constrained search and capacity pruning

Extends the ten-candidate enumerator with a separate exact branch-and-bound API for at most 32 candidate rows, 32 setup groups and 32 resources. Multiple one-time setup activations per measurement, nonnegative additive resource usage/capacity, and pair conflicts preserve downward-closed feasibility. Independent subsets suffice: deleting a redundant measurement cannot increase cost or resource use. Rank, cost, cardinality and lexicographic objectives retained. The producer uses projected rational rank; the verifier uses original augmented integer rank; they share validation and conservative pruning bounds. Rank relaxation, cheapest marginal costs, earliest indices and per-capacity cheapest usage give optimistic bounds. Explicit node limit (at most 100,000) raises RankSearchLimitError in either search, never an uncertified optimum. Previous local tight-capacity exhaustion under 1,024 nodes corrected by per-resource cardinality bounds. Exact source and test hashes recovered and verified. Rerun 118/118 local tests passed. Prior same-developer reference evidence: 240/240 exhaustive SymPy comparisons, 7,933 possible subsets, 2,076 feasible. Structured 32-candidate tests at capacity 0,3,8,16 pass under 1,024 nodes; this is not a worst-case bound. General combinatorial search, non-downward-closed feasibility (prerequisite selection, minimum usage), nonmonotone costs, scheduling and physical feasibility remain unsupported. No scientific threshold, default route or frozen change. No independent review or hosted certification claim. Do not advance to R7.4 on a claim that R7.3 is universally solved.


### R7.3 conflict-clique rank bound

A reproducible residual scalability gap remained: 32 candidates divided into four or eight disjoint conflict cliques exhausted the 1,024-node producer allowance even with zero costs and simple unit-vector observations. Partition the currently available candidates into conflict cliques by checking every pair through the adjacency sets. Each clique contributes at most one measurement, so its count bounds additional rank; intersect with prior rank and capacity bounds. Both producer and verifier now use this valid relaxation. Connected components are not cliques: a three-vertex path must still permit its two nonadjacent endpoints. All 123 focused tests passed (five new); all 240 exhaustive SymPy comparisons repeated, 7,933 subsets, 2,076 feasible. At 1,024 nodes, disjoint groups of 2/4/8 yield exact rank 2/4/8 and canonical optimal indices. A two-row mutually exclusive case is now certifiable at the verifier root; replace the exhaustion control with a budget-zero problem whose achievable rank exceeds its affordable rank, so exhaustion is still exercised. No universal tractability guarantee; 32-candidate and node limits remain engineering bounds. Keep R7.4 pending until remaining relevant implementation limitations are addressed.


### R7.3 — independently implemented verification bounds (2026-12-14)

Corrected a common-mode verification weakness. Deliberately corrupting each producer bound (capacity, conflict, objective) caused the earlier verifier to accept a suboptimal plan in all three negative controls. The verifier now independently extracts conflict cliques, computes cumulative capacity bounds and checks optimistic scores for each possible additional cardinality; it never invokes producer pruning helpers. Original-matrix integer rank remains distinct from projected rational rank. All 158 focused tests passed (35 added), including the three mutation controls and 32 unpruned two-column determinant reference cases (2,048 possible subsets). All 240 external-library SymPy comparisons repeated on the corrected source (7,933 possible subsets, 2,076 feasible). These are same-developer development checks, not independent review or a formal proof of implementation correctness. Worst-case combinatorial complexity and the node limit remain; general prerequisite/scheduling constraints and measured costs are not yet implemented. No scientific defaults, frozen files or acceptance gates changed.


### R7.3 — prerequisite-closed exact experiment selection (2026-12-14)

The downward-closed solver correctly eliminates rank-dependent rows only under its original contract. A dependent or zero row may be necessary when another measurement requires it. Added separate plan_prerequisite_rank_extension and verify_prerequisite_rank_extension APIs in the existing identifiability module. Edges are (dependent, required); malformed, duplicate, self and cyclic edges are rejected. The producer visits feasible prerequisite-closed subsets in deterministic topological order, retaining rank-neutral prerequisites and applying monotone capacity, conflict and shared setup constraints. Objective is maximum affordable rank, then minimum cost, measurement count and sorted index tuple; achievable rank remains budget-independent. The verifier independently enumerates subsets, checks implications directly and uses original-matrix integer rank, without producer pruning. Added 51 test cases (including 40 seeded comparisons) covering transitive reverse-index dependencies, zero and dependent rows, shared setup costs, conflicts, capacity, budget, malformed graphs, tampering and exhaustion. Focused local validation: 51/51 passed using reconstructed module fragments with matching FNV-1a fingerprints for the newly added source (8b9a2be76e887fd0), all eight invoked shared helper definitions (e0f7e08b92b394ff), and added test bodies (cf8fade0c57a1217). A separate SymPy exact-rank enumeration matched all 80 seeded instances (5,120 possible subsets; 782 feasible), including budget-free cases, zero and duplicate rows, and multiple shared setup groups. This is same-developer isolated evidence, not a full checkout, hosted regression matrix or independent scientific review; direct clone failed due to network/DNS access. The verifier currently requires the full subset count to fit its node allowance, so its default 100,000-node cap certifies at most 16 candidates regardless of problem structure; producer and verifier can exhaust and neither returns a certified optimum on exhaustion. General disjunction/minimum-usage constraints, temporal/resource scheduling, scalable independent verification and measured experimental costs remain implementation obligations. Costs and feasibility remain caller assumptions; no scientific promotion, frozen changes or governance exceptions. The existing corrective branch was fast-forwarded to the preceding five-commit R7.3 candidate, and new functionality consolidated into existing registered files to avoid introducing module-register drift.


### R7.3 — closure-aware independent prerequisite verification

R7.3 prerequisite-verifier closure propagation (2026-12-14): replace the preflight raw subset-count refusal with independent bitset transitive-closure branching. Including a candidate forces all ancestors; excluding it forces all descendants. The branches partition feasible closed subsets; monotone conflict and nonnegative capacity violations are safely rejected. The verifier retains original-matrix integer rank, budget-independent achievable rank and exact cost/cardinality/index objective, without invoking producer ordering or pruning (input graph validation remains shared). Count each visited decision node against the existing explicit bound; exhaustion still raises. Prediction before the isolated test: enumeration matches brute-force masks and both 32-candidate dependency chains fit 65 nodes but exhaust at 64. Observed: 1,000/1,000 randomized exhaustive set comparisons, 196,630 raw masks, both chains with 33 closed subsets at 65 nodes and explicit exhaustion at 64. These are isolated same-developer helper tests, not a full checkout or independent review. Added 42 repository regression cases pending hosted execution. Worst-case exponential complexity remains, particularly for sparse prerequisites; node counts are not directly comparable with the former theoretical subset bound. No defaults, frozen files, scientific thresholds or promotion changes.

### R7.3 — generalized Boolean and lower-bound resource constraints

R7.3 generalized Boolean selection and minimum resource usage (2026-12-14): experimental additive APIs plan_logic_rank_extension and verify_logic_rank_extension, using CNF signed literals +/-k (candidate k-1). They support conjunction, alternatives, conditional exclusion, mandatory choices, resource lower and upper bounds, shared setup costs and budgets; zero-rank rows are retained when required. An empty clause is malformed; contradictory valid clauses and budget-infeasible problems raise RankConstraintInfeasibleError in the planner, and the verifier rejects any claimed plan. The forward producer uses prefix feasibility and rational basis rank; the reverse verifier uses bitmask conditions, original integer-matrix rank and recomputed cost. Input validation is shared. The exact existing objective and explicit exhaustion are preserved. Local isolated tests: 97/97 passed, including 80 seeded exhaustive determinant-oracle problems (11,840 raw masks), malformed and infeasible inputs, tampering, a producer fault-injection control and 32 mandatory measurements solved at 65 visited nodes but exhausted at 64. Tested source and regression body FNV-1a fingerprints: 16989189d103a5c1 and ad148d33edbb8b8b. Ten reconstructed existing helper definitions matched fingerprints of the pinned parent. Direct full-checkout clone failed due to DNS; full hosted lint, type and regression tests remain unverified. Worst-case exponential complexity, physical/temporal scheduling, nonmonotone costs and measured-resource calibration remain out of scope. CNF expresses selection, not execution order. No frozen files, scientific defaults, acceptance thresholds or governance changes.

### R7.3 — Python 3.12 type baseline correction

Exact-head hosted run 49401005231 on f2c484a: Python 3.10 and 3.11 test jobs passed; 3.12 stopped at the full-package mypy baseline (apedp_dyn 27 findings, limit 25). Three findings in identifiability_geometry.py at lines 237, 398 and 504 arose from reusing an integer loop variable for an optional pivot lookup. Rename only the existing-basis loop index in all three functions; retain the pivot lookup and None guards unchanged. Prediction: remove the three assignment findings without altering rank or selection results; hosted confirmation pending. No baseline increase, suppression, scientific default, frozen plan or governance change. GPT-6.2.

### R7.3 — forced Boolean and resource assignment propagation

R7.3 Boolean-search forced assignment propagation (2026-12-15): the prefix/reverse enumerators previously branched even when clauses, conflicts or resource bounds forced a choice. Producer now propagates unit clauses, conflicts and per-variable lower/upper resource implications to a fixed point using sets. The independent verifier probes both tentative assignments against its bitmask feasibility predicates; rejects contradictory branches and forces the only possible assignment. Both preserve the complete feasible selection set (including dependent rows), exact objective, and explicit node-limit failure; a node now counts a propagated decision state, not each forced assignment. Prediction before isolated reference run: both enumerators match brute force and six structured 32-candidate cases resolve at one node; genuine branching at limit one raises. Observed: 1,500/1,500 exhaustive selection-set comparisons over 153,450 masks, no duplicates, six root-only cases (mandatory, reverse chain, minimum, maximum, conflict and contradiction), and both exhaustion controls passed. Exact replacement helper source FNV-1a 86150247cc1e2c40, SHA-256 97f4da63e3b393cb76edf292c1bb06a0f19388da4a89e1d9a912cafc05adc1e0. Five new parametrized repository controls plus revised mandatory/exhaustion control, pending hosted execution. Local tests exercised the two helpers, not the full repository; clone remains unavailable (DNS). Worst-case exponential feasible-set enumeration and extra work per propagated node remain limitations; no general speed guarantee. No scientific defaults, frozen files, thresholds or governance changes. GPT-6.2.

### R7.3 / R4.5.3 — stage consolidation candidate

Consolidation candidate (2026-12-16, GPT-6.2): owner directed reconciliation into stage. Preserve all history of corrective head 975c09a (34 commits beyond stage 393cbf5) and integration head 5d79c47 (PR #92, three commits beyond the same stage). Use the exact newer identifiability source blob 85908b98aa906eb5f89967c1f7c49842c8e2712b and test blob 7495c715b3e431618698a4ddcccd7d0961f70ef3, which retain all 33 previously named function/class definitions detected and all 60 previous named test/helper definitions, with nine additional named tests; this inventory check is not semantic equivalence or independent review. Preserve the older counterfactual memory, isolated parser, workflow failure diagnostics and their tests, both documentation histories, and the previously generated 566-module register (516 referenced, 50 unreferenced) because both modules are retained; add the newer canonical documentation row. New R7.3 objective/budget bounds, traversal and duplicate pruning are experimental. PR #92 reports 365 targeted tests and all four workflows passed on its validation branch; the old corrective head passed its four workflows and all three Python legs. These are parent-specific results, not validation of the combined tree. Prediction: combined hosted gates pass without weakening any safeguard; pending exact-head CI and review. Temporal scheduling, nonmonotone costs, measured cost calibration, general combinatorial scaling and external scientific/governance requirements remain open. No default route, scientific threshold, frozen file, trustee signature or master change authorized. Do not merge validation-only run branches or delete any refs until preservation and integration are verified.
