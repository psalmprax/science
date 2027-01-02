# Separate query-budget and finite identifiability diagnostic

**Development diagnostic only.** This does not change original max-four
benchmarks, production routes, entry thresholds, or governed promotion rules.
No tuning to either independently supplied panel. The previous R6 challenger
remains rejected as successor to R5.

## Finite minimax certificate

For a finite set of hypotheses S and a finite query q, each hypothesis
has a closed rational response interval I(q,h). The possible survivor
sets are S∩C(q,r), where C(q,r) contains exactly the hypotheses whose
interval contains response r. Interval endpoints and one midpoint per
adjacent pair exhaust all distinct nonempty survivor masks, including
endpoint ties. Define

    D(S) = 0                              if |S| ≤ 1
    D(S) = 1 + min_q max_r D(S∩C(q,r))     over queries for which every
                                            possible child strictly shrinks S

If no feasible minimax tree exists, D=∞. A query with an unchanged-state
outcome cannot improve worst-case depth: an adversary chooses that outcome
and a repeated identical query has no guaranteed new information. All useful
children are strict subsets, hence induction proves both the lower bound
and a constructive feasible minimax depth. This is **only** a finite
bounded-adversarial-response certificate; no probabilistic, continuous-query
or physical universal guarantee follows.

| Finite control | Exact worst-case reading count |
| --- | ---: |
| 16 binary-coded hypotheses, four queries | 4 |
| 5 one-hot hypotheses, error interval radius 0.1 | 4 |
| 9 one-hot hypotheses, error interval radius 0.1 | 8 |
| 13 one-hot hypotheses, error interval radius 0.1 | 12 |
| One-hot with touching intervals (radius 0.5) | unidentifiable |
| Identical responses | unidentifiable |

The one-hot matrices are also realized by the rational Lagrange polynomial
families L_h(t)=∏_(j≠h)(t−j)/(h−j), queried only at n designated integer
nodes. The exact proof does not apply to arbitrary off-grid queries. A
separate explicit remaining-query decision-tree enumerator cross-checked
1,000 random interval problems, with zero disagreements.

## Independently authored 100-row synthetic diagnostic

The source and protocol were frozen before a separate root agent supplied
100 new two-input rows (50/50, ten new families, independent seed
`root-independent-budget-202701020248`). Panel SHA-256:
`ddc346c30782ee7d3fd5ee47023ea87cddbf6993da7ce51230a79d67d58f0968`.
No formulas were shown to the builder before freeze. The evaluation uses
the existing 1% synthetic noise, [1,5] table and wider scoring. R5 and R6
candidate lists are each constructed once from training rows alone and
held fixed across the separately labelled 4/8/12 policy budgets. H4_4 is
a matched polynomial baseline, not a fresh product PySR search. The
unchanged finite-first H4 admission predicates and tolerances are used.
The oracle is **explicit truth leakage**: known true law including its
coefficients is supplied as incumbent, deliberately privileged to diagnose
candidate availability/prioritization. It is not discovery, not a
deployable algorithm, and not a rigorous statistical upper bound.

| Variant | Reports | Exact laws | Wrong | 95% upper wrong share | Actual readings |
| --- | ---: | ---: | ---: | ---: | ---: |
| H4_4 | 4 | 0 | 2 | 90.24% | 212 |
| R5_4 and R6_4 | 8 | 0 | 1 | 47.07% | 225 |
| R5_8 and R6_8 | 4 | 0 | 0 | 52.71% | 264 |
| R5_12 and R6_12 | 6 | 0 | 0 | 39.30% | 292 |
| Privileged oracle_4 | 96 | 96 | 0 | 3.07% | 397 |
| Privileged oracle_8 | 96 | 95 | 0 | 3.07% | 787 |
| Privileged oracle_12 | 95 | 94 | 0 | 3.10% | 1174 |

The R5 and R6 aggregate curves agree. Higher budgets eliminate the one
wrong R5/R6 report, but discover **zero exact laws** and worsen abstention
from 92/100 at four to 94/100 at twelve. Actual readings increase by
29.78% (225→292) despite tripling the allowed cap. Eight/twelve are
diagnostic only; no max-four promotion or comparison is implied.
At all three budgets, 87/100 R5/R6 cases stop after two readings. Only
12 hit the four cap, eight hit the eight cap, and seven hit the twelve cap.
The 4-reading oracle used four readings on 99/100 cases, but more
readings do not improve its exact-law count. More evidence can reject
an otherwise true candidate when modeled noise/uncertainty exceeds the
gate's fit; this result does not justify lowering any tolerance.

Per-stratum: analytic (50) R5/R6_4 report two (one wrong), at eight and
twelve abstain on all fifty. Nonalgebraic (50) R5/R6 report six/four/six
accurate approximations at 4/8/12, zero wrong and zero exact. The small
number of reports means neither real arm passes the per-arm confidence
criterion. With zero wrong, at least 29 reports are necessary for the
one-sided 95% upper share ≤10%. Retention from H4/R5/R6 exact reports is
unassessable (zero reference denominator). Oracle_4 accepted 48 exact
laws in each stratum, zero wrong, upper95 6.05% each; that privileged
diagnostic is not a discovery result.

## Causal interpretation, limited to this panel

Initial candidate exact recall under the unchanged scorer:
- R5: 0/100
- R6: 6/100, all in one sine-product family. No such candidate was
  eventually admitted at any budget; each run stopped after two readings
  (two not pinned, four refuted). That is not exhaustion of the four cap.

A refit may change constants, so initial exact recall is not a categorical
structural-absence proof. Nevertheless the matched curves and high
privileged oracle success at only four readings strongly identify
candidate recall, prioritization and uncertainty/refit as the practical
bottleneck on this panel, rather than external measurement budget alone.
The finite theorem establishes that a four-reading guarantee can fail
on other finite families, not that four is universally sufficient.

No discovery route is promoted. The next step is a distinct general
symbolic open-family proposal search (train-only generation, independent
new panel), not further tuning to either revealed panel or changing
acceptance tolerances. The old 4-reading and production benchmarks remain
unchanged.

## Evidence and validation

The independent count-only verifier checks all 100 supplied row keys,
truth digests, all ten arms, measurement budget/uniqueness per row, report
counts and one-sided confidence bounds. The experimental run took ~204
wall-clock seconds from log creation to receipt write with three workers;
individual arm CPU timings were not measured, and the oracle's compute
and extra readings are not compared as competitive practical performance.

See [new hash-addressed evidence](../benchmarks/query_budget_dev/manifest.json)
for frozen protocol/source hashes, panel, row-level receipts, independent
aggregation, exact rational certificates and Lagrange examples. Reproduce
using `scripts/eval_query_budget.py --panel PANEL.json --out RECEIPT.json`.
Local 41 focused tests passed, including finite certificates and unchanged
H4/R5/R6/exception hygiene regressions. New-module strict typing and lint
clean, all four canonical audit artifacts match. No external cold-review
certification or governance signature is claimed.
