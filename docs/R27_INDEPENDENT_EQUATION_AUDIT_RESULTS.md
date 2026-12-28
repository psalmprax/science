# Independent numerical audit of existing R18 H4 equations

**Status: audit-only development evidence, not a promotion or a physical-law discovery.** See the pre-execution [fixed plan](R27_INDEPENDENT_EQUATION_AUDIT_PLAN.md). Base stage `3725660f156f1c06d4d29628fa3c2a86e19ab4c1`. The independent evaluator checks the numerical behavior of the reported formulas exactly as stored, without the prior proposer, SymPy evaluator, or original referee. It imports no discovery routes. The raw source receipt and all threshold specification files remain byte-identical.

## Domain and observed result

All **247/247 reported H4 equations** from the **419 completed** curriculum/trap rows were evaluated. The remaining 172 no-report rows remain no-report rows; none was converted to a candidate. Each equation received four fresh independent panels of 1,024 random points, two within `[1,5]` and two on the capped wider `[0.5,7]` envelope. All 988 panels were testable; 1,010,858 truth-eligible points remained from 1,011,712 draws. Under the existing wider-domain policy, 587 truth-nonfinite points and 267 above the truth cap were excluded and recorded. Zero candidate predictions were invalid at eligible points.

| Original receipt label | Reports | All 4 fresh clean panels R² ≥ 0.999 | At least one fresh R² failure | At least one fixed-law Gaussian rejection |
|---|---:|---:|---:|---:|
| True form | 118 | 118 | 0 | 17 |
| Accurate alternative | 119 | 119 | 0 | 70 |
| Wrong | 10 | 1 | 9 | 9 |
| Total | 247 | 238 | 9 | 96 |

The nine clean-panel failures and nine fixed-law Gaussian failures are not the same nine. Their union finds all ten historical wrong reports, but it would also reject 17 of 118 historically true-form fitted candidates and 70 of 119 historically accurate alternatives. This is **not** a candidate-admission improvement. In particular, the noise-only null conditions on fixed coefficients; parameter fitting uncertainty is not propagated, and sufficiently large fresh panels can reject even a useful fitted approximation. Do not select the union veto for promotion. Fresh clean R² and strict fixed-coefficient consistency measure different things.

Two useful disagreement witnesses:

- Curriculum `20261206|WRONG-REPORT-DIAGNOSIS-2026-12|drawn3|65|365`: minimum fresh R² 0.9980449659660602, fails clean accuracy but not strict noise-only test.
- Trap `WRONG-REPORT-DIAGNOSIS-2026-12|traps3|trap2|4`: minimum fresh R² 0.9990815207239064, passes clean threshold but rejects fixed-coefficient Gaussian consistency.

## Controls and uncertainty

- Paired exact generating-law positive controls: **0/988 rejected** by the Gaussian cutoff.
- Paired +8σ offset negative controls: **988/988 rejected**.
- Independent 80-decimal-digit mpmath spot check on each panel's worst finite residual: 1,976 scalar truth/candidate comparisons, zero finiteness disagreements; max normalized float/MP discrepancy 6.167670818513216e-10. This is empirical numerical agreement, not rigorous all-domain interval arithmetic.
- Exact equal-tailed Clopper–Pearson intervals are retained per panel for the eligible-draw probability of an error larger than 3σ or a domain failure, conditional on the observed wider cap. Bonferroni allocation is 0.05/988 per interval; fixed-law Gaussian tests use the conservative chi-square tail inequality with 0.05/(2×988) per candidate/positive-control test. Those coverage statements assume independent random samples and the known synthetic noise law; they do not prove unknown physical behavior.
- The 1% synthetic noise scale is reconstructed from the source key's prescribed calibration draw using an independent scalar truth implementation; it is not estimated from the candidate's residuals. Fresh panels do not reuse the original solver's row stream.

## Reproduction and limits

`PYTHONPATH=. python scripts/audit_r18_h4_independent.py --out /tmp/apedp-h4-audit.json` (runtime versions pinned in the summary). The source data member is read from the exact digest-pinned R18 archive; no archived executable is run. `benchmarks/independent_equation_audit/R27_H4_independent_summary.json` records sources, procedure, counts, both SHA-256 digests and runtime versions; `R27_H4_independent_receipt.json.gz` contains all per-candidate/each-panel results, witness coordinates, binomial intervals and numerical controls. The decompressed receipt SHA-256 is `12ca03f21c6369cdc95ad612391923b62f1f7be8c92363170aab8caf35ea1364`.

This is independent numerical measurement of **disclosed synthetic structures** and new random points, not a blind set of new structures, physical data or an all-domain proof. Actual historical PySR SVD-row replay remains outstanding. The earlier H4 trap marks still miss; no threshold, default route, verdict, receipt label, canonical spec or governance signature is changed. Next work should include independent parameter-uncertainty propagation on fresh structures, a failure-resistant numerical proof backend with directed interval arithmetic, and cold-reviewed blindness before any promotion.

Validation after implementation: the full diagnostic was executed twice in independent local processes and returned byte-identical raw receipts. The 88 focused tests (new law audit, AXIOM IR certificate/R2/schedule, documentation/spec integrity, wider rows, report share, contrast beyond and its multi-confirm/evaluation runners) passed under ordinary pytest setup. Pinned Ruff 0.17.8 passed on all new Python files. Existing governance-manifest mismatch warning persists, and the full repository suite was not run; no signature authority is implied.
