# PREREG-OVERMIND-X-APEDP-REFEREE-INTEGRATION-004

Status: frozen before the dedicated CI evaluation.
Purpose: test whether the current APEDP ODE route can reject or abstain on
nonlinear candidate equations, and whether accepted complete systems survive
a separate forward integration test.

## Data partitions

- Development seed family: 20261206, 24 systems, used only to select the
  expanded-basis threshold by the v3 leave-one-trajectory-out procedure.
- Held-out seed family: 20270317, 12 systems.
- Each held-out system has eight noisy training trajectories, four separate
  noisy confirmation trajectories, and four fresh noiseless forward-test
  trajectories. All three partitions share the same hidden coefficients for
  that held-out system; their initial conditions are independent.
- 201 samples per trajectory at dt = 0.01; initial conditions sampled from
  [-4, 4] in each state; observation noise SD 0.001.

## Candidate generation

Two candidates are produced from the same training observations:
1. Expanded STLSQ with the development-selected threshold.
2. Expanded stability selection, using eight leave-one-trajectory-out fits
   and a 75% support-frequency cutoff.

The fixed formula is passed to the current APEDP `route_in_force` as a
candidate proposer. The route also adds its existing sparse-polynomial
proposer, fit guard, contrast confirmation on the four independent confirmation
trajectories, and precision pruning. PySR is deliberately not run: this
experiment isolates APEDP adjudication of the candidate-generation methods,
not PySR's search quality.

## Forward test

The accepted component laws are assembled into a three-equation field and
integrated from the four untouched forward-test initial conditions. A system
is a forward pass only if mean state R2 >= 0.95 and worst-state R2 >= 0.85.
An incomplete field is an abstention, not a partial promotion.

A component false promotion is a reported law whose relative right-hand-side
error exceeds 5% on the untouched forward-test trajectories. A system-level
false promotion is a complete reported field that fails the forward R2
criteria. These definitions are fixed before evaluation.

## Metrics

- Candidate structural precision, recall and F1 before APEDP adjudication.
- APEDP-reported component laws, abstentions, and false promotions.
- Mean reported-component RHS error on untouched forward states.
- Complete systems, forward passes, forward rejections and abstentions.
- Runtime and proposer fit-call counts.

## Reporting boundary

Report both candidate-generation arms and every abstention/rejection. The
benchmark tests the current APEDP route with fixed candidate formulas; it does
not invoke APEDP's own PySR search. It is a synthetic finite-grammar study,
not an out-of-grammar or frontier-model comparison. No default route or
frozen specification may be modified based on this run.
