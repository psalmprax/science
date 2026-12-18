# PREREG-OVERMIND-X-PRECISION-AWARE-CONTRAST-007

Status: frozen before the dedicated CI evaluation.
Purpose: test on a fresh synthetic seed family whether flooring the contrast
test's estimated absolute noise scale at the confirmation trajectory's
independently estimated derivative precision improves complete-system recovery
without increasing false promotions.

## Hypothesis

When confirmation trajectories have noisier derivative estimates than
development trajectories, APEDP's contrast confirmation can reject an accurate
candidate because it estimates measurement noise from development residuals
alone. A conservative lower bound based on the confirmation partition's
WindowRows.rate_sd may prevent these false rejections while preserving
abstention and false-promotion control.

The intervention changes only the noise-scale value used inside contrast
confirmation. Candidate equations, fitted coefficients, candidate generation,
measurement pool, target callback, contrast row selection, residual adequacy,
precision pruning, and forward audit are otherwise identical.

## Data and partitions

- Development seed: 20261206, 24 systems. This is used only for the existing
  expanded-library leave-one-trajectory-out threshold selection.
- Fresh held-out coefficient seed: 20280419, 24 systems. This seed family has
  not been used in prior OVERMIND-X/APEDP benchmark runs.
- Each held-out system has eight noisy training trajectories, four independent
  noisy confirmation trajectories, and four untouched noiseless forward-test
  trajectories. All partitions share that system's hidden coefficients but
  use independent initial conditions.
- 201 samples per trajectory, dt = 0.01, initial conditions sampled uniformly
  from [-4, 4] in each state, state observation noise SD = 0.001.
- The equations and feature grammar are exactly those of model-selection v3
  and integration-004. The experiment tests the referee calibration change,
  not a new discovery grammar.

## Candidate generation and paired arms

Two candidate-generation methods are evaluated separately:
1. Expanded STLSQ with threshold selected only on the development seed family.
2. Expanded stability selection using eight leave-one-trajectory-out fits and
   the existing 75% support-frequency cutoff.

For each method, baseline and treatment receive the same held-out seed,
candidate-generation method, candidate equations, training observations,
confirmation trajectories, and forward-test trajectories. Candidate
generation is deterministic and the runner asserts identical per-system
candidate structural metrics between paired arms.

- **Baseline:** current APEDP route, unchanged.
- **Treatment:** during each component's contrast-confirmation call, replace
  the candidate noise scale sigma with max(sigma, confirmation rate_sd).
  The confirmation rate_sd is computed from the confirmation trajectory's
  local polynomial fit residuals and derivative functional in WindowRows.
  It is available from the observed state trajectories and does not use the
  contrast measurement callback's RHS target values.

The treatment floors the scale only for the duration of one component
adjudication and restores the original function in a finally block. It does
not edit APEDP source files or the default route. After contrast confirmation,
the ordinary residual-adequacy check, precision pruning and complete-system
forward integration execute unchanged.

## Primary endpoint

For each held-out system, success is a **complete-system forward pass**:
all three component laws are reported and the assembled vector field meets
mean state R2 >= 0.95 and worst trajectory-state R2 >= 0.85 on the four
untouched forward-test trajectories.

For each candidate-generation method, compare treatment and baseline with a
paired one-sided exact sign test over discordant system outcomes. Family-wise
alpha is 0.05 across the two candidate-generation methods, so each method
uses alpha = 0.025 (Bonferroni).

A method passes the primary criterion only when:
- treatment has more paired complete-system forward-pass wins than losses;
- its one-sided exact sign-test p-value is below 0.025;
- component false promotions do not increase versus baseline;
- complete-system forward rejects do not increase versus baseline; and
- the number of complete systems does not decrease.

The overall experiment passes only if **both** candidate-generation methods
pass their primary criteria. A non-pass is reported as a negative or
inconclusive result, not repaired by changing the endpoint or threshold.

## Safety and secondary outcomes

- Component false promotion: a reported component law with >5% relative RHS
  error on untouched forward trajectories.
- Complete-system forward rejection: complete reported field with mean state
  R2 < 0.95 or worst-state R2 < 0.85.
- Report candidate precision/recall/F1, component reports and abstentions,
  false promotions, complete systems, forward passes/rejects/abstentions,
  mean RHS error, mean forward R2, noise-floor activations and runtimes.
- Report paired per-system component coverage and complete-system outcomes.
- Retain the raw JSON artifact. Do not suppress abstentions or failed systems.

## Integrity constraints

The held-out seed 20280419 is not used for development tuning or manual
threshold selection. The result is not used to modify this protocol after
execution. If implementation or CI fails, fix only code/engineering defects,
retain the same seed and endpoints, and rerun the frozen protocol.

This is a finite-grammar synthetic experiment. It does not evaluate APEDP's
own PySR search, discover mechanisms outside the supplied feature grammar,
or establish superiority over PySR, SINDy, Claude, or frontier LLMs. Even a
pass on this protocol would not justify changing the default APEDP route:
independent seed families and broader calibration tests would still be needed.
