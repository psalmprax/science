# PREREG-OVERMIND-X-MODEL-SELECTION-002

Status: frozen before the dedicated CI evaluation.
Purpose: test whether development-only threshold tuning and stability selection
reduce false discoveries in an expanded nonlinear ODE feature library.

## Hypothesis

A wider nonlinear feature library increases the risk of correlated, spurious
terms. Selecting the STLSQ threshold on development trajectories and requiring
support stability across trajectory folds may improve the precision/recall
trade-off and held-out right-hand-side prediction relative to fixed-threshold
expanded STLSQ.

## Development and held-out seed families

- Development seed: 20261206.
- Held-out seed: 20270119.
- 24 systems per family by default; 3 trajectories/system; 501 samples/trajectory.
- The held-out seed family is not used for threshold selection.
- Coefficients and initial conditions are generated independently by the
  deterministic generator. Held-out trajectories for each system use different
  initial conditions but the same coefficients as the corresponding hidden
  system.

## Threshold selection

For polynomial and expanded libraries separately, evaluate thresholds
[0.025, 0.05, 0.08, 0.12, 0.18, 0.25] on development systems using
leave-one-trajectory-out validation. Select the threshold minimizing mean
validation objective:

log(relative validation SSE) + k * log(n) / n,

where k is the number of selected equation terms and n is the validation
sample count. No held-out system or held-out initial condition is used to
select thresholds.

## Evaluation arms

1. Polynomial STLSQ with its development-selected threshold.
2. Expanded STLSQ with fixed threshold 0.08 (historical comparison).
3. Expanded STLSQ with its development-selected threshold.
4. Expanded stability selection: fit three leave-one-trajectory-out models
   using the development-selected expanded threshold, retain terms selected
   in at least two of three folds, then refit on all training trajectories
   using only that support.

The stability arm uses more least-squares fits; report fit-call count and
elapsed time. Do not describe compute as matched across arms.

## Metrics

- Structural precision, recall, F1, false terms and missed terms.
- Relative coefficient error against evaluator-only ground truth.
- Relative right-hand-side error on independently initialized held-out
  trajectories, computed against the exact hidden RHS.
- Number of selected terms, fit-call count and elapsed time.

## Reporting and decision rule

Report every arm. Do not declare success from recall alone. The stability
method is promising only if it reduces false terms without unacceptable
loss of recall and does not materially worsen held-out RHS error. Report
all failures and non-finite results. This benchmark does not include the
production APEDP referee, PySR, or an independent SINDy implementation and
cannot establish superiority over frontier models or general STEM discovery.

## Reproduction

```bash
python -m pip install numpy scipy
python -m pytest tests/test_overmind_x_model_selection.py -q
PYTHONPATH=. python scripts/benchmark_overmind_x_model_selection.py --output overmind_x_model_selection_002.json
```
