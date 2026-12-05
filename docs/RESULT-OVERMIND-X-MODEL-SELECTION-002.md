# RESULT-OVERMIND-X-MODEL-SELECTION-002

Status: successful execution of the frozen workflow; scientifically negative.
Protocol: PREREG-OVERMIND-X-MODEL-SELECTION-002.
Revision evaluated: `944ea7241254687fedb01d2580f3e7ff3122541c`.
Workflow: https://github.com/psalmprax/science/actions/runs/47508425006
Artifact: https://github.com/psalmprax/science/actions/runs/47508425006/artifacts/15927693690

## Held-out result

Thresholds were selected on 24 development systems (seed 20261206) by
leave-one-trajectory-out validation. Both polynomial and expanded libraries
selected threshold 0.25. Evaluation used 24 held-out systems (seed 20270119),
three training trajectories and separate initial conditions for held-out
prediction. All arms received the same noisy training observations.

| Method | Precision | Recall | F1 | False terms | Missed terms | Mean held-out RHS relative error | Relative coefficient error | Fit calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Polynomial STLSQ, CV threshold | 50.28% | 37.50% | 42.96% | 89 | 150 | 0.4131 | 0.9265 | 24 |
| Expanded STLSQ, fixed 0.08 | 17.61% | 98.75% | 29.89% | 1,109 | 3 | 13.7121 | 2,817.21 | 24 |
| Expanded STLSQ, CV threshold | 17.11% | 93.33% | 28.92% | 1,085 | 16 | 13.5183 | 2,797.38 | 24 |
| Expanded stability selection | 17.55% | 99.58% | 29.84% | 1,123 | 1 | 13.5532 | 2,794.66 | 96 |

## Interpretation

This version is a clear failure for the expanded feature library. Threshold
tuning and three-fold support stability did not control the large number of
spurious nonlinear terms. Stability selection recovered almost every planted
term but selected 1,123 false terms and produced very poor held-out RHS
generalization.

This result must remain visible. It motivated version 003, which changed the
experimental design to broader initial-condition excitation, eight
trajectories per system, RMS feature scaling and eight-fold trajectory
stability. Version 003 is a new protocol and seed family, not a retroactive
correction of this failure.

## Limitations

- Synthetic generator and finite feature grammar only.
- Development threshold selection uses trajectory-level prediction objective,
  not evaluator truth.
- This is a model-selection experiment, not an APEDP referee or PySR/SINDy
  comparison.
- It does not establish out-of-grammar mechanism discovery or frontier-model
  superiority.
