# PREREG-OVERMIND-X-END-TO-END-ODE-001

Status: protocol frozen in source control before the dedicated CI run.
Classification: synthetic benchmark; no claim of external scientific discovery.

## Question

Does adding trigonometric and rational terms to a sparse-regression candidate
library improve structural recovery and held-out right-hand-side prediction
over a polynomial-only sparse-regression baseline when the learner receives
only noisy state trajectories?

## Data generation

- Three state variables and three coupled ODE components.
- 24 independently seeded systems by default; 3 trajectories/system.
- 501 equally spaced observations/trajectory, step 0.02.
- Observation noise is Gaussian with standard deviation 0.001.
- The hidden equations combine linear, bilinear, trigonometric and rational
  terms. Coefficients and initial conditions are generated from fixed seeded
  distributions in the benchmark source.
- The ground-truth equations and coefficients are retained by the evaluator.
  They are not passed to either learner.
- The learner receives noisy states and numerical derivatives estimated from
  those noisy states by the same Savitzky-Golay filter.

## Arms

1. Polynomial STLSQ: constant, linear and degree-two polynomial basis.
2. Expanded STLSQ: the identical polynomial basis plus sine, cosine and
   rational features.

Both arms use identical trajectories, derivative estimates, threshold,
least-squares solver and held-out trajectories. No arm gets extra observations
or extra compute by design. This comparison isolates basis expansion; it does
not compare PySR, the production APEDP route, or a neural model.

## Primary metrics

- Structural precision, recall and F1 against exact nonzero support.
- False and missed terms.
- Mean and median relative right-hand-side error on independently generated
  held-out trajectories.

The held-out trajectory seed is offset from the training seed. The evaluator
retains exact support and equations; no candidate list is supplied to the
learner. This benchmark evaluates equation recovery and RHS generalization,
not long-horizon chaotic trajectory prediction.

## Decision and reporting

Report both arms regardless of outcome. Do not select a winner from a single
metric. A structural-recovery gain accompanied by worse held-out RHS error is
not an unqualified success. A false-term increase must be reported, not hidden
behind F1. No threshold or generator change is allowed after observing the
default run without creating a new protocol version and new seed family.

This protocol is committed before the dedicated workflow is run. Its results
will be a first confirmatory execution of this frozen synthetic protocol, not
evidence of superiority over frontier models or of discovery outside the
specified generator family.

## Reproduction

```bash
python -m pip install numpy scipy
python scripts/benchmark_overmind_x_end_to_end.py --output overmind_x_end_to_end_ode_001.json
python -m pytest tests/test_overmind_x_end_to_end_ode.py -q
```
