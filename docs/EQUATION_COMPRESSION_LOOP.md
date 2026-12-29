# APEDP — audit-only proof-gated equation compression loop

**Status: audit-only; experimental structure optimizer, not a discovery route.**

## Objective and protocol

Analogous to repeated verified CCX reduction, the objective here is to reduce
scalar arithmetic/function operations while preserving each original law's exact
real-valued function and conservative domain. Existing inaccurate laws must
remain inaccurate; this is not a new physics claim. No source truth labels,
confirmation points, scientific thresholds or prior synthetic audit decisions
are supplied to the optimizer. No default, trustee signature or frozen spec is
changed. The working prediction was that shared subexpressions and repeated
factorization should reduce the operation count on a subset of the existing
H4 archive, not on all formulas and not necessarily runtime.

1. Load and SHA-256-check the same 247 H4 reports used by R27–R30.
2. Represent each original AST as a lazily evaluated structurally shared DAG.
3. Enumerate every one-subtree pairwise common-factor or common-denominator
   merge; exact integer powers 1–8 may be decomposed during factor proposals.
4. Check each cheaper candidate against the immutable original using a separate
   rational polynomial checker. Repeated reciprocals, analytic functions and
   other powers are conservative opaque atoms with canonical arguments. The
   domain ledger must match exactly, so removing a removable singularity is
   refused. No symbolic CAS self-certification.
5. Retain the strictly lower uniquely counted operation cost, with deterministic
   ties; refeed it until the finite neighbourhood has no cheaper proven move.
   Integer strict descent bounds iterations; this is a local plateau, not global
   optimality. No holdout feedback into the loop.
6. Probe final values with the existing independent AST evaluator at fresh
   deterministic inputs drawn from three ranges and explicit zero/near-zero
   controls. Report numerical errors and non-finite/domain status separately.

## Measured result on the complete frozen archive

| Metric | Baseline | Completed loop |
| --- | ---: | ---: |
| Direct AST operation occurrences | 2,364 | — |
| Unique DAG operation nodes | 1,947 | 1,874 |
| Exact-equivalent equations | 247 | 247 |
| Source-tree vs final DAG reduction | — | 20.73% |
| Already-shared DAG vs final DAG reduction | — | 3.75% |
| Strictly improved beyond baseline DAG sharing | — | 47 / 247 |
| Strictly improved versus source AST | — | 66 / 247 |
| Accepted rewrites / longest accepted chain | — | 73 / 4 |
| Enumerated neighbours / finite plateaux | — | 537 / 247 |

Every result independently proved exact; 247/247 coefficient-offset controls
and 247/247 domain-hole controls were rejected. There were 6,669 fresh probe
rows, 6,360 finite high-precision pairs, 309 jointly non-finite pairs, zero
float or high-precision domain disagreements; maximum scaled difference versus
the source was 0 on high-precision-to-float outputs and 3.5861e-14 in ordinary
floating evaluation. These are engineering numerical diagnostics, **not**
statistical law confirmation or a universal numerical stability guarantee.
Operation counts do not guarantee runtime improvement; memoization itself has a
cost. Exact algebra assumes mathematical real semantics, while IEEE arithmetic
can change rounding/overflow order. The proof checker has finite grammar and
resource bounds. A source formula can still be false; a smaller expression does
not turn an empirical candidate into a proven law.

## Reproduction

```sh
PYTHONPATH=. python scripts/audit_equation_compression_loop.py --out /tmp/apedp-compression.json
PYTHONPATH=. python scripts/audit_equation_compression_loop.py --verify benchmarks/equation_compression_loop/receipt.json
pytest tests/test_equation_compression_loop.py
```

[Machine-readable receipt](../benchmarks/equation_compression_loop/receipt.json)
contains original and final expressions, corpus fingerprints, strict per-step
acceptance, cheaper proposal rejections, final plateaux and numerical checks.
Baseline corpus SHA-256: `30aba52161d97f2228c16a1f6e3aa4241a47e64e23d655045bbd9edc383ccea2`.
Final expression SHA-256: `7fad040a2d2a9a6da45f1e1c82238e378068683fad93d577d3349456638c0f59`.
