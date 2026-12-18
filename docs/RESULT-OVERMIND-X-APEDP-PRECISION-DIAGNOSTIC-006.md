# RESULT-OVERMIND-X-APEDP-PRECISION-DIAGNOSTIC-006

Status: successful post-hoc diagnostic and paired counterfactual; not confirmatory.
Protocol note: `docs/DIAGNOSTIC-OVERMIND-X-PRECISION-AWARE-CONTRAST-006.md`.
Workflow: https://github.com/psalmprax/science/actions/runs/47544326203
Raw artifact: https://github.com/psalmprax/science/actions/runs/47544326203/artifacts/15942912799

## Dataset and selection

This run reuses the already-inspected systems 0, 7 and 9 from the integration-004
held-out family, with expanded CV and expanded stability candidate generation:
six system/method cases and 18 component decisions. These systems were selected
after the original integration output was inspected. The result is a diagnostic
of route behavior, not a new held-out or confirmatory evaluation.

## Paired contrast counterfactual

For each component, the existing contrast result was retained. A second call
used the same candidate predictions, confirmation pool and recorded target
values, but inflated each candidate's stored development residual scale only
when it was below the confirmation partition's `WindowRows.rate_sd`. Fitted
coefficients, candidate formulas, basis matrices and coefficient covariance
inputs were preserved. The adjusted result was not fed back into APEDP's route;
the actual route action remains the original one.

### Main observation: accurate system-7 component 0

| Quantity | Original contrast | Precision-aware counterfactual |
|---|---:|---:|
| Contrast verdict | no_survivor | equivalent_class |
| Survivor p-value | 1.83e-7 | 0.8271 |
| Confirmation rate SD | — | 0.008921 |
| Candidate forward RHS relative error | 0.2007% | 0.2007% |

The corresponding training rate SD was 0.004104. The candidate is highly
accurate on the untouched forward trajectories. The precision floor changes
the contrast result from rejection to an equivalence class, not to unique
support. This is the expected abstention-preserving outcome when the available
evidence does not distinguish close candidate laws.

### Inaccurate candidates remain challenged

- System 7, component 2, expanded CV: forward RHS error 53.08%; contrast
  remains `no_survivor` after the floor (p-value 1.11e-12 to 2.21e-7).
- System 0, component 2, expanded stability: forward RHS error 11.32%; the
  contrast call itself is not what withheld it. The route returned
  `widen_search` after its development residual-adequacy check failed, and
  this counterfactual does not bypass that gate.
- System 7, component 2, expanded stability: forward RHS error 0.3223%;
  contrast moves from `unique` to `equivalent_class` (p-value 0.0681 to
  0.9841), preserving a report while weakening the uniqueness claim.

Other selected p-values rise when the confirmation rate SD floor exceeds the
development residual scale. The full component-by-component values are in the
raw JSON artifact.

## What this establishes, and what it does not

The diagnostic supports a plausible explanation for at least one false
negative: the contrast test was calibrated from development residuals even
though the independent confirmation trajectory had more uncertain derivative
estimates. Using the confirmation partition's known rate uncertainty can turn
that rejection into a non-unique equivalence class without rescuing the
selected, badly inaccurate candidates.

This is not evidence that the revised rule has a calibrated false-positive
rate. The systems were selected after seeing the earlier result, the same
confirmation labels are used by both paired calculations, and the altered
contrast result was not passed through the route's subsequent adequacy step.
No reported system-level coverage gain is claimed from this diagnostic.

A new preregistered seed family is required. PREREG-OVERMIND-X-PRECISION-AWARE-
CONTRAST-007 compares the unchanged route against the precision-floor wrapper
through the entire route, including residual adequacy, precision pruning and
untouched forward evaluation. The production route remains unchanged pending
that result.
