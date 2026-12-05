# PREREG-OVERMIND-X-MODEL-SELECTION-003

Status: frozen before the dedicated CI evaluation.
Purpose: evaluate threshold selection and stability selection after correcting
the weak-excitation and feature-scaling defects exposed by version 002.

## Hypothesis

A wider nonlinear basis can recover the planted mechanisms only when the
observations sufficiently excite the state space and the feature scaling makes
sparsity thresholds interpretable. Development-only threshold tuning and
trajectory-fold stability selection may reduce false terms while retaining
held-out prediction.

## Data generation

- Three coupled ODE state variables and 24 systems per seed family.
- Eight training trajectories and eight independent held-out trajectories
  per system.
- 201 samples per trajectory at dt = 0.01 (two time units).
- Initial conditions are sampled uniformly from [-4, 4] in each state.
- Observation noise is Gaussian with standard deviation 0.001.
- The true equations contain linear, bilinear, trigonometric and rational terms.
- Development seed: 20261206. Held-out coefficient seed: 20270203.
- The held-out seed family is not used for threshold selection. Held-out
  trajectories use separate initial conditions but the same coefficients as
  the corresponding held-out system.
- The learner receives only noisy state trajectories and Savitzky-Golay
  derivative estimates. The evaluator accesses equations and coefficients
  only after the learner has produced its fitted model.

## Feature scaling and threshold selection

Every feature column is divided by its root-mean-square value, not its L2 norm.
For polynomial and expanded libraries separately, evaluate thresholds
[0.005, 0.01, 0.02, 0.04, 0.08] on development systems using
leave-one-trajectory-out validation. Select the threshold minimizing mean
validation objective:

log(relative validation SSE) + k * log(n) / n,

where k is the number of selected equation terms and n is the validation sample
count. No held-out system or held-out initial condition is used to select
thresholds.

## Evaluation arms

1. Polynomial STLSQ with its development-selected threshold.
2. Expanded STLSQ with fixed threshold 0.02.
3. Expanded STLSQ with its development-selected threshold.
4. Expanded stability selection: fit eight leave-one-trajectory-out models
   using the development-selected expanded threshold, retain terms selected
   in at least 75% of folds, then refit on all training trajectories using
   only that support.

The stability arm uses more least-squares fits; report fit-call count and
elapsed time. Do not describe compute as matched across arms.

## Metrics

- Structural precision, recall, F1, false terms and missed terms.
- Relative coefficient error against evaluator-only ground truth.
- Relative right-hand-side error on independently initialized held-out
  trajectories, computed against the exact hidden RHS.
- Number of selected terms, fit-call count and elapsed time.

## Reporting and decision rule

Report every arm. A promising result requires materially fewer false terms
than v2 without a major loss of recall, alongside low held-out RHS and
coefficient errors. Report all failures and non-finite results. This benchmark
does not include the production APEDP referee, PySR, or an independent SINDy
implementation and cannot establish superiority over frontier models or
general STEM discovery.

## Reproduction

```bash
python -m pip install numpy scipy pytest
python -m pytest tests/test_overmind_x_model_selection_v3.py -q
PYTHONPATH=. python scripts/benchmark_overmind_x_model_selection_v3.py --output overmind_x_model_selection_003.json
```
