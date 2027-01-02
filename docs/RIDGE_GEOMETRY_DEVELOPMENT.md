# R6 joint-coordinate ridge challenge (independently authored panel)

**Experimental only; rejected as successor to R5.** The in-force route,
frozen source evidence, four-reading budget, admission predicates, and
governance manifest remain unchanged.

## Procedure

Exact starting PR #105 head: `e91451cdddbc1e93c7d9daa8d994cc8b916709ef`.
The candidate module, evaluator and protocol were frozen before a separate
challenge author (root agent) generated 160 previously unseen cases from 16
families, split 80/80 into analytic/rational and transcendental challenge
strata. The builder did not inspect the panel formulas before execution and
did not change the frozen code or protocol after reveal. Panel SHA-256:
`8e709dd85c2caf6856f28dad418d7a72b619b68ad7dd4c4114bb8de6440ae2fc`.
This is an independently authored synthetic panel in this research run,
not external scientific peer review or a formal production promotion
preregistration. The common baseline is a 1–4 degree polynomial candidate
pool, not a fresh product PySR search. Original curriculum table generation,
1% noise, wider-row scoring, incumbent and measurement source are matched.
All variants were allowed ≤4 unique external measurements per table; R6
was allowed at most two additional candidates, not an equal compute budget.
No result was selected by truth.

## Independently authored 160-row result

| Stratum | Variant | Reports | Exact laws | Wrong | One-sided 95% wrong-share upper | Abstain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| analytic/rational (80) | H4/R5 | 29 | 0 | 0 | 9.81% | 51 |
| analytic/rational (80) | R6 | 32 | 0 | 0 | 8.94% | 48 |
| transcendental (80) | H4/R5 | 3 | 0 | 0 | 63.16% | 77 |
| transcendental (80) | R6 | 5 | 0 | 0 | 45.07% | 75 |

R6 makes five additional accurate-beyond reports (37/160 vs 32/160),
but discovers zero exact laws; H4 and R5 also discover zero. True-law
retention is unassessable (zero reference true-law denominator), the
transcendental stratum fails the confidence bound, and the original frozen
criterion for incremental unsupported exact discovery/no new wrong reports
is not met. The overall 0/37 wrong must not be used to rescue the failed
stratum. R6 used 406 readings versus R5 392 and H4 388; no row exceeded
four or repeated a measurement coordinate.

A separate count-only verifier matched all 160 panel keys, truth hashes,
family/stratum labels, measurement limits and exact one-sided confidence
bounds. A separate closed AST interpreter using Python scalar math (not
SymPy/NumPy expression evaluation) retested all 32/32 H4, 32/32 R5 and
37/37 R6 reported laws on 1024 new inside and 2048 new wider candidate
points per problem, applying the existing truth-range cap and R²≥0.999
line. Every reported law passed both finite numeric panels (minimum wider
R² 0.9992103). That corroborates accurate approximation but does not prove
structural identity or universal correctness.

## Disclosed controls, kept separate

On 64 previously disclosed two-input synthetic controls with a new common
measurement draw, the supported stratum kept 31 exact laws and zero wrong
in R5 and R6. The previously unsupported 32-case stratum went from R5
8 reports/0 exact/0 wrong (upper95 31.23%) to R6 31 reports/23 exact/0 wrong
(upper95 9.21%). These gains do not reproduce on the independent panel
and must not be presented as generalized invention.

A separate historical replay appended the same frozen R6 candidate
module to all 293 two-input candidate pools of the actual prior product
search, leaving 126 one-input rows unchanged. On the full 120 trap and
299 curriculum cohorts, R6 exactly ties R5 aggregates:
- Traps: 1/92 wrong, 36/38 original true retained, 64 total exact,
  436 measurements.
- Curriculum: 8/183 wrong, 57/60 original true retained, 81 total exact,
  951 measurements.

No improvement on historical search-recall is established. The strongest
R5 development benchmark remains preserved.

## Artifacts and reproducibility

See [new hash-addressed evidence](../benchmarks/ridge_geometry_dev/manifest.json)
for the independently supplied panel, frozen protocol and source hashes,
raw row-level receipt, independent counts and supplemental scalar recheck.
The disclosed-control and historical replay records are also retained.
Use `scripts/eval_ridge_challenge.py --panel PANEL.json --out RECEIPT.json`.
No source/runner changes were made after panel generation. The next
research campaign must use genuinely new independently supplied structures
and first improve true-form recall (e.g. validation of prospective
expression-grammar searches), not tune this candidate against the revealed
panel. A cold review, owner permission and production search validation
remain outstanding.

Local validation on final source: 41 focused regression tests passed,
zero strict mypy findings in the new module, lint clean and all four
canonical audit artifacts matched. Governance signature warning remains.
