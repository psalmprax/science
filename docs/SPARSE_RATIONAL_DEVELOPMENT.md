# Experimental R8 sparse rational representation

**Development only.** No production defaults, original max-four query cap,
admission thresholds, frozen evidence or governance signatures changed.
R5 remains the strongest disclosed historical benchmark; prior independent
negative panels are retained and are not used in the R8 trial.

A bounded sparse implicit representation seeks

    f(x0,x1) = P(x0,x1) / Q(x0,x1)

with numerator and denominator monomials of total degree at most three.
A normalized homogeneous linear pilot supplies a denominator gauge; for any
fixed denominator, variable projection solves the numerator's linear
least-squares problem against the training response. Nonlinear optimization
adjusts only the remaining denominator coefficients, followed by deterministic
backward elimination of small normalized support terms. Internal 80/20
training validation ranks proposals with a model-complexity penalty.
No external measurements, known truth or wider independent rows enter
proposal fitting. At most four rational candidates are appended to the
existing R5 projected pool; R6 is compared separately.

### Exact representation certificate, not truth

The chosen denominator pivot normalizes the polynomial quotient without
changing its value. Every other inferred coefficient is emitted as a
decimal Float, so the existing H4 uncertainty logic still treats it as a
fitted parameter. The exact finite decimal-rational P/Q representation is
checked by symbolic cross multiplication and five rational probe points
(at least three must be nonpoles). An independent closed AST interpreter
uses exact Fraction polynomial arithmetic and cross-multiplies the emitted
numerator/denominator against the recorded support coefficients, then
replays the exact rational probes. This independently proves equality of
the represented rational functions on their common domain, not correctness
of the learned coefficients or physical law. It does not convert uncertain
estimated decimal parameters into falsely exact constants in the gate.

Independent controls verified 100 generic valid rational quotient identities,
500 exact probe comparisons, and rejected all 100 altered expressions.
The direct unit recovers a known compositional ratio on unseen points,
checks representation identity and confirms the existing gate sees its
learned float parameters; malformed/tampered examples are refused.

### Independent challenge

Exact starting head: `a35caf298e2f455965443bf845b30b15eaba9d5a`.
The source, evaluator and protocol were frozen before a separate root agent
created a new independent 80-row panel; panel SHA-256:
`3d93fee5b26db15d21aa2dc276293ab7a7b208e890115c530340fe3a4cbdfaf7`.
The candidate builder did not inspect its formulas before freeze, and
made no modifications after reveal. All arms retain original max-four
unique external readings, incumbent, query noise stream by ordinal,
1% synthetic noise and wider scoring. Common H4 is degree 1–4 polynomial
baseline, not a fresh product PySR search. Candidate-form recall is scored
only after selection; no truth label influences candidate/gate.
The rational search adds at most 14 degree/gauge paths, each with at most
19 sparse elimination stages and at most 45 nonlinear objective evaluations
per stage. This is additional compute; the reading budget, not compute
effort, is matched.

## Complete independent challenge: specialization gain, general rejection

| 40-row stratum | Variant | Initial exact pool recall | Reports | Exact laws | Wrong | 95% upper wrong share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rational | H4/R5/R6 | 0 | 10 | 0 | 0 | 25.89% |
| Rational | R8 | 25 | 34 | 24 | 0 | 8.43% |
| Nonalgebraic | H4 | 0 | 4 | 0 | 1 | 75.14% |
| Nonalgebraic | R5/R6 | 0 | 9 | 0 | 3 | 65.51% |
| Nonalgebraic | R8 | 0 | 9 | 0 | 4 | 74.86% |
| Total (80) | H4 | 0 | 14 | 0 | 1 | 29.67% |
| Total (80) | R5/R6 | 0 | 19 | 0 | 3 | 35.94% |
| Total (80) | R8 | 25 | 43 | 24 | 4 | 20.04% |

On the independently authored rational stratum, R8 recovers 25/40 exact
forms in its initial pool, then admits 24/40 exact laws under the unchanged
four-measurement gate (fractional-affine 10/10, quadratic-over-separable
8/10, coupled-difference 6/10, nested-rational 0/10). Zero wrong among
34 reports gives upper95 8.43%. This is a genuine scoped exact-discovery
gain on independently generated synthetic structures. The previous R5
exact reference denominator is zero, so retention cannot be assessed.

**The general successor criterion fails.** Nonalgebraic candidates produce
no new exact laws, and wrong reports increase from 3/9 (33.33%) to 4/9
(44.44%), upper95 74.86%. Neither pooling nor the rational specialization
can rescue that failed stratum. R8 remains experimental and must not
replace R5 or be promoted in production. A future scoped selector would
need a genuinely new independent panel; no adaptation is performed here.

Actual readings: H4 190, R5/R6 200, R8 255; rational stratum 100→149 and
nonalgebraic 100→106 relative to R5. No row exceeded four or repeated a
reading coordinate. Entire four-arm trial took approximately 369 seconds
wall-clock with three workers; no separate per-arm CPU measurement.

Independent verification: all 320/320 emitted candidate quotients
cross-multiply identically in an independent Fraction AST polynomial
evaluator and pass 1600/1600 exact probe comparisons. Full count audit
verifies the 80 panel rows and each per-arm measurement cap. Separate
fresh inside/wider closed-AST scalar numeric evaluation independently
reproduces H4 13 pass/1 fail, R5/R6 16 pass/3 fail, and R8 39 pass/4 fail.
All 34/34 rational R8 reports pass the wider scalar check, including the
24 exact-law reports in both inside and wider panels; nonalgebraic R8
5 pass/4 fail independently corroborates the adverse count. These
are finite synthetic validations, not a universal theorem, unrestricted
symbolic discovery, physical discovery, or formal external peer review.

## Reproduction and safeguards

See [new hash-addressed evidence](../benchmarks/sparse_rational_dev/manifest.json)
for frozen source/protocol, independently supplied panel, raw report and
proposal certificates, independent count/exact representation and numeric
rechecks. Run `scripts/eval_rational_challenge.py --panel PANEL.json --out RECEIPT.json`.
New local validation: 45 focused regression tests passed, zero strict
mypy findings in the new module, lint clean and all four canonical audit
checks matched. No default, threshold or source change after panel reveal;
no prior negative evidence altered. External cold review and governance
authorization still outstanding.
