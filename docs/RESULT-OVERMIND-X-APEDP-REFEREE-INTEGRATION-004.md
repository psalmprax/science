# RESULT-OVERMIND-X-APEDP-REFEREE-INTEGRATION-004

Status: corrected adapter replay completed; **not a fresh confirmatory run**.
Protocol: PREREG-OVERMIND-X-APEDP-REFEREE-INTEGRATION-004.
Corrected evaluation run: https://github.com/psalmprax/science/actions/runs/47536955789
Raw artifact: https://github.com/psalmprax/science/actions/runs/47536955789/artifacts/15939942241
Adapter correction: commit `50eb8ae0e06b4710002ffbaadbc8de8b06bc7193`.

## Why this is a corrected replay

The first evaluation exposed a benchmark adapter defect: interaction monomials
`xy`, `xz` and `yz` were not translated into APEDP's `x0*x1`, `x0*x2`
and `x1*x2` names. The original result is invalid as evidence about APEDP
adjudication and is not reported here.

The candidate adapter was fixed and regression-tested; the full 12-system
protocol was then rerun. However, the seed family had already been inspected
while diagnosing the adapter defect. This result is therefore a corrected
reproduction on a previously inspected seed family, not a new blind
confirmation. A new held-out seed family is required for a confirmatory claim.

## Held-out results

The held-out family contains 12 systems, each with eight training trajectories,
four separate confirmation trajectories, and four untouched forward-test
trajectories. The candidate threshold was selected on the development seed
family only. All systems use a finite synthetic feature grammar.

| Metric | Expanded CV | Expanded stability |
|---|---:|---:|
| Candidate precision | 87.31% | 95.00% |
| Candidate recall | 97.50% | 95.00% |
| Candidate F1 | 92.13% | 95.00% |
| Candidate false / missed terms | 17 / 3 | 6 / 6 |
| APEDP component laws reported | 31 / 36 | 28 / 36 |
| APEDP component abstentions | 5 | 8 |
| False promotions (>5% forward RHS error) | 0 | 0 |
| Complete systems | 9 / 12 | 5 / 12 |
| Forward-pass systems | 9 | 5 |
| Forward-reject systems | 0 | 0 |
| Incomplete-system abstentions | 3 | 7 |
| Mean reported-component forward RHS relative error | 0.1893% | 0.1832% |
| Mean forward state R² on complete systems | 0.999856 | 0.999925 |
| Candidate-generation fit calls | 12 | 108 |
| Elapsed time | 228.3 s | 230.5 s |

The component false-promotion criterion was fixed as a reported law with more
than 5% relative right-hand-side error on untouched forward trajectories. A
complete system also had to meet mean state R² >= 0.95 and worst-state R² >=
0.85. Incomplete systems were counted as abstentions, not partial promotions.

## Interpretation

The expanded-CV candidate arm produced more complete systems (9/12 versus
5/12). Stability selection produced a higher candidate structural F1 (95% vs
92.13%) and fewer false terms, but that conservatism did not translate into
more complete APEDP systems.

No component false promotions occurred in either arm. That is a useful
precision result for this synthetic task. It does not by itself establish the
long-run false-promotion rate.

A selected post-hoc diagnostic also found a possible false-negative case:
system 7, component 0, had an externally evaluated candidate RHS error of
about 0.20% but APEDP returned `widen_search`. This indicates that the
confirmation procedure may be too sensitive to changes in derivative
measurement precision between training and confirmation trajectories.
This is one selected case, not an estimate of the false-negative rate.

## Scope and limitations

- The equations are generated from a finite, known feature grammar.
- APEDP adjudicates externally generated fixed candidate formulas; this
  experiment does not measure APEDP's own PySR search.
- The sparse polynomial proposer remains part of APEDP's existing ODE route.
- The route can abstain on accurate candidates; coverage remains incomplete.
- This is not an out-of-grammar mechanism-discovery test or a comparison with
  PySR, SINDy, Claude, or a frontier LLM.
- The result is a corrected replay on a seed family already inspected after
  the original adapter failure, not fresh confirmatory evidence.

No default ODE route or frozen specification was changed.
