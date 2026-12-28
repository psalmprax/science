# R28–R30: independent parameter calibration and active confirmation

**Status: audit-only development on disclosed synthetic R18 H4 candidate equations. No promotion or change to frozen fixed-law thresholds, stage verdicts, defaults or governance.** Base `ca6efcc7a4d512dd809dbf04da2e00229a416de4`. The earlier R27 audit was freshly rerun and reproduced byte-for-byte (`12ca03f21c6369cdc95ad612391923b62f1f7be8c92363170aab8caf35ea1364`), rather than overwriting its receipt.

## Conditional uncertainty, not changing the null

Three independent developments follow the pre-execution plans [R28](R28_PARAMETER_UNCERTAINTY_AUDIT_PLAN.md), [R29](R29_DOMAIN_AWARE_PARAMETER_CALIBRATION_PLAN.md), [R30](R30_CALIBRATION_ONLY_CHALLENGE_PLAN.md). The first split estimates existing decimal parameters or variable-projected shape; the second independent split fits amplitudes of the frozen additive terms. If a true law belongs to that learned linear span and Gaussian measurement sigma is known, the independent holdout residual divided by sigma has covariance `I+C Cᵀ`, where `C=B V S⁻¹` for the appropriately scaled calibration SVD `A=U S Vᵀ`. A second thin SVD of `C` whitens the residual without an unstable matrix inverse or dense panel covariance. The test uses the same conservative Gaussian chi-square tail criterion; original fixed-coefficient rejection is retained separately at the original multiplicity. Conditional exactness does not extend to an unknown nonlinear shape or unknown physical noise. Full-rank/conditioning checks, negative controls and explicit refusals protect against unsupported use. This calibrates a *new* model, not an admission of the old coefficients.

| Diagnostic (247 disclosed reports) | True-form not rejected /118 | Accurate alternatives not rejected /119 | Historically wrong rejected /10 | Wrong refused | Wrong not rejected |
|---|---:|---:|---:|---:|---:|
| R27 fixed original, prior independently reproduced | 101 | 49 | 9 | 0 | 1 |
| R28 fresh fixed original | 98 | 45 | 9 | 0 | 1 |
| R28 inside amplitude covariance | 103 | 67 | 9 | 0 | 1 |
| R28 inside nonlinear shape + amplitude covariance | 96 | 58 | 8 | 1 | 1 |
| R29 fresh fixed original | 98 | 50 | 10 | 0 | 0 |
| R29 matched inside amplitude covariance | 104 | 68 | 9 | 0 | 1 |
| R29 broader measured amplitude covariance | 103 | 73 | 6 | 0 | 4 |
| **R29 broader variable-projection shape + amplitude covariance** | **118** | **98** | 5 | 1 | 4 |
| R30 matched random new challenge (same R29 learned shape) | 118 | 111 | 4 | 1 | 5 |
| **R30 calibration-only disagreement design (same budget)** | **116** | 82 | **8** | 1 | **1** |
| R29 + R30 disagreement, both required not to reject | 116 | 82 | 8 | 1 | 1 |

Refusals are not detections or admissions. R29 full variable projection repaired the measured true-form fixed-coefficient gap: 118/118 true forms passed fresh clean R²≥0.999 and all four covariance checks, with 116/119 accurate alternatives passing clean R² (three refused). It required extra synthetic wider-domain labels: 505,856 valid wider measurements across both shape/amplitude splits, from 506,788 attempts (932 source refusals); matched inside/broad amplitude-only controls use only the independent 2,048-row amplitude split. Do not count unmeasured wider evidence for real systems. As the original wrong-coefficient models were refit, four previously wrong formulas now evade the exact conditional noise test. The additional R30 design picks only from **first** calibration disagreement versus local quadratic regression, not the second amplitude-fit noise, truth labels or holdout scores. At 256 eligible points/domain it rejects eight old wrong versus four for random; the two true-form rejections offset part of the retention gain. The R29+R30 analytical conjunction detects eight wrong plus explicit refusal, with 116/118 historical true forms retained. R29 and R30 failure-to-reject does not certify truth. No single setting simultaneously establishes every true structure and excludes every inaccurate/rival structure.

The remaining not-rejected wrong case is `WRONG-REPORT-DIAGNOSIS-2026-12|traps3|trap2|69`. Its reported rational approximation mimics the synthetic sine-plus-reciprocal law after independent broad-domain calibration; clean R² ranges approximately 0.99988–0.99993 and normalized amplitude design condition is ~3.27×10⁸. The original formula was rejected at the fixed-law criterion and that verdict remains intact. A broad recalibrated rational approximation is not a discovery of an exact sine law. Do not call it such or tune a cutoff retrospectively against that one case.

## Controls, provenance and reproducibility

R28 and R29 each tested all 988 fresh panels; exact generating-law controls 0/988 rejected and +8σ offset controls 988/988 rejected in each. R30 tested 972 panels (four shape refusals × four arm/domain panels); 0 positive-control failures and all 972 offsets rejected. R30 matched random used 124,509 source attempts, targeted disagreement 125,929, for the same eligible budget; 1,420 extra source attempts are explicit. An independent dense covariance evaluation agrees with the low-rank implementation within 1e-11 relative in tests. A 512-repetition known in-span simulation with extrapolation and a distinct wrong quadratic control, documented in `summary.json`, checks that covariance-aware scoring restores nominal calibration whereas naïve fixed scoring does not. This is diagnostic 95% chi-square calibration, not the audit cutoff.

All 97 related regression tests passed including 9 new methods, the R27 audit, R2/R1 IR certificates, wider rows, report share, contrast beyond/multi-confirm and evaluation runners, documentation/spec integrity. Pinned Ruff passes all new Python files. Stale governance signature warning is unchanged; full repository suite not claimed.

Reproduce the exact raw receipts using each script with `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and `--out <new.json>` (`scripts/audit_r28_parameters.py`, `scripts/audit_r29_domain_calibration.py`, `scripts/audit_r30_calibration_challenge.py`). `benchmarks/parameter_uncertainty_audit/summary.json` pins decompressed/compressed digests, runtime versions, all panel tallies, combined dispositions and empirical controls. Gzip receipts preserve every measured result, source cost, fitted parameter, amplitude rank/condition, and intervention refusal. R27 and all source observations remain unchanged. No cold-approved blind external data, full nonlinear confidence region, physical measurements, or global equation discovery advantage has been established.

The 512-repetition independent control yielded **32/512 false rejections** with predictive covariance (6.25%, nominal 5%), versus **439/512** naïve fixed predictions (85.74%) under the extrapolating known-null experiment, and **512/512** rejection of the wrong quadratic alternative. These are control-specific results; the production gate's tolerances are not inferred from them.
