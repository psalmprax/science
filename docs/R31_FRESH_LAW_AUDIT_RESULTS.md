# R31 independent execution review: fresh synthetic validation of frozen R29/R30

**Audit-only.** No production thresholds, historical judgments, source receipts, governance signatures, or default routing changed. No claim of external blindness: the fixture author knows the laws, and frozen audit functions generate measurements from synthetic truth. The [plan](R31_FRESH_LAW_AUDIT_PLAN.md), exact fixtures, and runner hashes were committed before execution (26e093f). Four candidate classes across eight distinct hand-authored generating families use fresh per-candidate seeds; the original R29 and R30 multiplicity, noise, policy and budgets are unchanged. Valid and wrong denominators count all assigned candidates, including any refusal.

| Criterion | Exact truth (8) | Perturbed same shape (8) | Omitted term (8) | Alternative basis (8) |
|---|---:|---:|---:|---:|
| R29 covariance not rejected | 8 | 8 | 0 | 0 |
| R30 disagreement not rejected | 8 | 8 | 0 | 0 |
| R30 random not rejected | 8 | 8 | 0 | 1 |
| Both R29 and R30 not rejected | 8 | 8 | 0 | 0 |

No refusal; all 256 generating-law control panels passed and all 256 +8σ offset controls were rejected. Only **2 of 8 alternative bases** qualify as demonstrably close using all-four-panel clean R² ≥0.999 after R29 calibration; both were nonetheless statistically rejected. Every exact/same-shape case met that clean accuracy criterion, while no omitted-term case did. The combined retention is 16/16 structurally valid (100%, descriptive exact 95% interval 79.41–100%) and 0/16 structurally wrong (0%, 0–20.59%). Small, hand-authored, non-random fixture families do not justify a population error-rate claim, let alone universal <5% wrong retention. R29 and R30 targeted alone are tied on this fresh sample; R30 random retains one wrong alternative. Unknown physical noise, nonlinear shape uncertainty and intrinsically nonidentifiable laws remain unresolved. None of the candidates is promoted to production.

## Historical reproduction

R30 was rerun on all 247 old cases: every summary count and all per-case disagreement/random dispositions match the frozen receipt exactly. The ten historically wrong reports retain their original labels. Targeted R30 rejects 8, refuses 1 (`traps3|trap2|4`), and does not reject 1 (`traps3|trap2|69`). The prior statistical refusal/non-rejection does not cure original wrong production reports. 241/247 full row objects differ at numeric precision under the local NumPy 2.5.5/SciPy 1.18.1 environment; this was not byte-identical reproduction. Historical source and archive unchanged. Original decompressed SHA256 `727031bfed78ca5f2aaf9b9ce858543096b47e7306eba32c6722389912082e68`; new replay file SHA256 `9366436f725089ccd0396e50b9241b4a252ada02d80bb54973368597583944dc`. No changes were justified to frozen methods based on either replay.

## Reproduction and independent review

```sh
sha256sum -c benchmarks/parameter_uncertainty_audit/R31_frozen.sha256
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/audit_r31_fresh_laws.py --out new.json
```

Raw fresh SHA256 `f7e5cb5ab390d9f82714cabecda0886a48305730f22534af0d86c0e44fc4f2ee`; complete compressed evidence in `benchmarks/parameter_uncertainty_audit/R31_fresh_law_receipt.json.gz`. Python 3.12.16; NumPy 2.5.5; SciPy 1.18.1. The coordinator (not author of runner or fixtures) reviewed the result counts and limitations before publication and confirmed the distinction between synthetic retention and population/real-world inference. The initial local regression run had a missing `pint` dependency; installed third-party dependencies outside checkout, reran the five relevant files and passed 30/30. The inherited stale governance warning remains: only registered trustees can sign. Hosted CI not yet verified.

### Expanded local regression and engineering correction

Pinned Ruff 0.17.8 passes the fresh runner, receipt test, and corrected GA test. The additional receipt test recomputes all dispositions and control counts directly from raw panels, checks all assigned cases and pinned file digests, and passes. The prescribed dynamic regression was split to avoid indefinite Python fallback: the 223-test remainder after the native GA file completed with **212 passed, 12 skipped** (including one collection skip), zero failed. Native GA unit/integration subset initially had **6 passed, 2 failed, 2 deselected**. One failure was a genuine unit-test setup defect: the test injected a bridge that raises but did not make its availability/mock import independent of a native wheel installation. The unit test now explicitly provides those mock preconditions. Both the corrected simulated-failure test and the unchanged missing-native strict guard passed. Production behavior and the real-native strict-success integration test were not changed. The latter remains failed because this environment lacks `apedp_kernel`; there is no Cargo/rustc available to build it. Long Python fallback was stopped rather than claiming native execution; one other native-only test was not run. The full prescribed suite is therefore not certified. Hosted PR #104's sampled prior-head failed job had no steps and HTTP 404 logs; no hosted CI pass credited.
