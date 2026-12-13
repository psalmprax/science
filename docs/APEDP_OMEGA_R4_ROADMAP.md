# APEDP-OMEGA — R4 search cartography and computational memory roadmap

Status: experimental, development-only. Baseline revision: fd9178feb55c4c18bd42c68e98f1758da7645295. This is a working roadmap, not a certification or claim of scientific superiority. The numbering below consolidates the R4 work discussed so far; future subdivisions are proposed planning identifiers.

## Governance and sequencing

- Work on the development PR #87 branch; stage integration only after review. Never merge execution-only branches.
- Address limitations and verify each gate before advancing. Do not equate committed code, tests written, passing lint, or partial CI with completed scientific validation.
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
| R4.5.3 | Authenticated history and resource hardening | INCOMPLETE — current gate | All subgates below resolved or explicitly externally blocked; no silent waiver |
| R4.5.4 | Automatic dataset fingerprint and measured costs | BLOCKED | Canonical dataset identity, measured CPU/wall/memory, provenance, no caller-asserted measurements presented as verified |
| R4.5.5 | Context fingerprinting | BLOCKED | Bind representation, units, noise, domain, split, configuration and source revision; collision and missing-metadata controls |
| R4.5.6 | Cross-domain transfer | BLOCKED | Frozen unseen development families, negative transfer controls, independent evidence |
| R4.5.7 | Evidence-backed strategy retrieval | BLOCKED | Retrieve competing strategies with uncertainty, abstain on unsupported context; never bypass referee |
| R4.5.8 | Adversarial and independent validation | BLOCKED | Independent review, reproducible benchmarks, leakage and tampering traps |
| R4.6 (proposed) | Integrated cartography evaluation | BLOCKED | Controlled equal-budget comparisons and independent frozen evaluation; report failures and uncertainty |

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
| P | Integration | Resolve PR #87 conflicts against stage, preserve stage-only work, regenerate audit artifacts, rerun full checks and review. No master direct merge. |

## Existing implementation evidence

Modules: apedp_dyn/discovery_l2/search_cartography.py, counterfactual_conditioning.py, counterfactual_representation.py, counterfactual_memory.py and corresponding tests. Important commits: 1e03d06 (cartography), 2e208a8 (diagnostics), eaf275d (conditioning), 4231fbf (representations), 5126fdc (receipts), c1d8798 (SQLite), 6ecc82b (history), 90f5d3f (batch append), 38fdef2 (restore strict audit gate), a1d45b9 (structural bounds), 8fcd650 (structural tests), 9e7a070 (quarantine), 8e786e5 (quarantine tests), fe4a106 (downgrade detection), 98b1904 (authority-backed migration), fd9178f (migration tests).

Last observed CI run 48935852214 on fd9178f: five passed gates (Python quality, referee isolation, Lean core, research regressions, governance); three running (Rust, wheel, generated audit); Python regression suites not yet observed. Four preceding runs cancelled. This is a historical observation, not current live status. Avoid rapid commits that cancel verification. A documentation commit may also trigger cancellation; inspect the replacement run.

## Dependencies outside R4

R0: resolve PR and baseline CI. R1: distinguish 600 historical saved-pool replays from 600 full current-search reruns; require complete trace evidence. R2: controlled MOSAIC-X four-arm experiment. R3: typed representation compiler. R5: residual mechanism tomography. R6: operator invention. R7: identifiability geometry. R8: experiment compiler. R9: mathematical inheritance. R10: proof-carrying transformations. R11: recursive search invention. R12: bounded impossibility certificates. R13: competitive evaluation. R14: external replication. These are roadmap goals, not verified completed capabilities.

## Exit criteria and reporting

For each gate record exact commit, commands, CI run, actual outcomes, negative controls, resource measurements, remaining limitations and reviewer identity where applicable. Distinguish IMPLEMENTED_UNVERIFIED, VERIFIED_DEVELOPMENT, BLOCKED_EXTERNAL and COMPLETE. R4.5.4 remains blocked until R4.5.3 is resolved; external blockers must be reported, not silently waived. Scientific superiority requires independent frozen-family comparisons and replication, not this roadmap.
