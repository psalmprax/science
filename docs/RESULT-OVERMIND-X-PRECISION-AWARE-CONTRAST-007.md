# RESULT-OVERMIND-X-PRECISION-AWARE-CONTRAST-007

Status: completed; **preregistered primary criterion not met**.
Protocol: [PREREG-OVERMIND-X-PRECISION-AWARE-CONTRAST-007](PREREG-OVERMIND-X-PRECISION-AWARE-CONTRAST-007.md).
Workflow: https://github.com/psalmprax/science/actions/runs/47545736312
Raw artifact: https://github.com/psalmprax/science/actions/runs/47545736312/artifacts/15943794850
Evaluated commit: `eef0b1873b3d9bead1d4b6a088ba8974133d1d3f`.

## Design and integrity

The frozen protocol compared the current APEDP contrast rule with a precision-aware
variant on 24 fresh held-out synthetic systems (coefficient seed 20280419).
Each system had eight noisy training trajectories, four independent noisy
confirmation trajectories, and four untouched noiseless forward-test
trajectories. The finite equation grammar is the same as model-selection v3
and integration-004.

The treatment changed only the contrast noise-scale floor:
`max(development_noise_scale, confirmation_WindowRows.rate_sd)`.
Candidate equations, coefficients, training observations, confirmation
trajectories, residual-adequacy checks, precision pruning and forward audits
were otherwise paired. The runner retained candidate formula strings and
SHA-256 digests and checked that baseline and treatment received identical
candidate equations for every system. All 24 paired hashes matched for each
candidate-generation method.

The `WindowRows.rate_sd` value is an empirical derivative-precision proxy
estimated from local-polynomial fit residuals and derivative functionals. It
can include local approximation error as well as measurement noise; it is
not a pure instrument-noise measurement.

## Primary results

A complete-system forward pass requires all three component laws to be
reported and the assembled field to meet mean state R² >= 0.95 and worst-state
R² >= 0.85 on untouched trajectories.

| Method / arm | Component reports | Component abstentions | False promotions | Complete systems | Forward passes | Forward rejects | Forward abstentions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Expanded CV — baseline | 58 | 14 | 0 | 14 | 14 | 0 | 10 |
| Expanded CV — precision floor | 63 | 9 | 0 | 16 | 16 | 0 | 8 |
| Expanded stability — baseline | 48 | 24 | 0 | 9 | 9 | 0 | 15 |
| Expanded stability — precision floor | 52 | 20 | 0 | 9 | 9 | 0 | 15 |

| Paired primary analysis | Expanded CV | Expanded stability |
|---|---:|---:|
| Paired system wins | 2 | 0 |
| Paired system losses | 0 | 0 |
| Paired system ties | 22 | 24 |
| One-sided exact sign-test p-value | 0.25 | 1.0 |
| Bonferroni-adjusted alpha | 0.025 | 0.025 |
| Primary criterion | **Fail** | **Fail** |

The CV treatment increased complete-system passes from 14 to 16, with no
paired losses and no increase in false promotions or forward rejects. However,
the two discordant wins are insufficient for statistical significance
(p=0.25). Stability selection had no change in complete-system passes. The
overall preregistered rule required both methods to pass; it therefore failed.

## Secondary outcomes

Candidate-generation metrics were identical between paired arms, as expected
because candidate generation was unchanged.

| Candidate method | Precision | Recall | F1 | False terms | Missed terms |
|---|---:|---:|---:|---:|---:|
| Expanded CV | 90.98% | 96.67% | 93.74% | 23 | 8 |
| Expanded stability | 97.37% | 92.50% | 94.87% | 6 | 18 |

Mean forward state R² among complete systems was 0.999946 for expanded CV
baseline and 0.999945 for its treatment; for expanded stability it was
0.999951 in both arms. No component false promotions (>5% untouched forward
RHS relative error) or complete-system forward rejects occurred in any arm.

The precision floor activated for 104 of 360 noise-scale evaluations across
the experiment. The largest observed floor-to-original-scale multiplier was
2.628. These activations changed some component-level decisions and increased
coverage, but did not yield a statistically reliable gain in complete-system
forward passes.

## Interpretation and decision

This experiment does **not** validate the precision-aware intervention under
the preregistered success rule. The small CV coverage increase is exploratory
within this experiment and must not be presented as a confirmed improvement.
The stability arm did not improve its system-level endpoint.

The correct engineering decision is to retain the current APEDP contrast rule
and leave the production route unchanged. Do not tune the floor, relax
acceptance thresholds, or redefine the endpoint using this held-out result.
Any further attempt should be a separately preregistered experiment with a
new seed family and a more direct calibration measurement that can distinguish
observation noise from local-polynomial approximation error.

## Scope limitations

- Finite synthetic equation family and known feature grammar.
- APEDP adjudicates externally generated candidate formulas; this does not
  evaluate APEDP's own PySR candidate search.
- No out-of-grammar mechanism discovery or comparison against PySR, SINDy,
  Claude, or frontier LLMs.
- A zero observed false-promotion count in 24 systems is not proof of a zero
  population false-promotion rate.
- This negative result applies to this intervention and protocol, not to all
  possible precision-aware calibration methods.

No default ODE route or frozen specification was changed.
