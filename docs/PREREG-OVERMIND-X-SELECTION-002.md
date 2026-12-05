# PREREG-OVERMIND-X-SELECTION-002

Status: frozen before the dedicated CI execution.
Classification: synthetic development-tuned selection experiment.

## Question

Can block-subsample stability selection reduce false nonlinear terms relative
to fixed-threshold STLSQ while retaining structural recovery and held-out RHS
accuracy on a new seed family?

## Generator and split

Use the existing three-state ODE generator and its fixed mixed polynomial,
trigonometric and rational feature library. Development systems use seed
20261206 (12 systems). Blind systems use seed 20300117 (24 systems).
The blind seed is not used for hyperparameter selection.

For each system, the first two trajectories are used for fitting. The third
trajectory is reserved for development validation. Blind generalization is
measured on three fresh trajectories generated with the same system
coefficients and an offset initial-condition seed.

## Methods

- Reference: expanded-library STLSQ with threshold 0.08.
- Candidate: block-subsample stability selection. Twenty subsamples are drawn;
  each subsample contains 70% of contiguous 25-row blocks. Each is fit with
  STLSQ; a feature is retained when its selection frequency exceeds the chosen
  cutoff. Retained features are refit on all fitting rows.

Development search grid:
- STLSQ threshold: 0.04, 0.08, 0.12.
- Inclusion frequency: 0.60, 0.70, 0.80.

The development evaluator uses exact support to select the hyperparameter
pair by mean structural F1, then mean false terms, then validation RHS error.
This is explicitly supervised tuning on synthetic development systems.
No blind-system truth, outputs or metrics are consulted during tuning.

## Primary blind metrics

Mean per-system structural precision, recall and F1; mean false and missed
terms; mean and median held-out RHS relative error; mean selected terms.
Report both methods and all metrics. Do not select or retune after blind
evaluation.

## Interpretation

A reduction in false terms is not a win if it collapses recall or materially
worsens held-out RHS error. Results are limited to this generator and feature
grammar. This is not a comparison with production APEDP, PySR, external SINDy,
LLMs, or frontier models. The block subsampling reduces but does not eliminate
time-series dependence and is not a formal guarantee of stability-selection
error control.

## Reproduction

```bash
python -m pip install numpy scipy
python -m pytest tests/test_overmind_x_selection.py -q
python scripts/benchmark_overmind_x_selection.py --output overmind_x_selection_002.json
```
