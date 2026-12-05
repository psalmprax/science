# RESULT-OVERMIND-X-END-TO-END-ODE-001

Status: first frozen CI execution completed successfully for the end-to-end workflow.
Code revision evaluated: `f38b2e07d8c9c963726db1f5131b87e31055a8d0`.
Workflow: https://github.com/psalmprax/science/actions/runs/47504052937
Artifact: https://github.com/psalmprax/science/actions/runs/47504052937/artifacts/15925982602

## Result

24 generated three-state systems, each with three training trajectories of 501 samples,
were evaluated. The learner received noisy state trajectories and Savitzky-Golay
derivative estimates. Held-out trajectories used different initial conditions but the
same hidden coefficients for each system.

| Method | Structural precision | Structural recall | Structural F1 | False terms | Missed terms | Mean held-out RHS relative error | Median held-out RHS relative error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Polynomial STLSQ | 0.3352 | 0.4917 | 0.3986 | 234 | 122 | 0.5689 | 0.4278 |
| Expanded polynomial + trigonometric + rational STLSQ | 0.1736 | 0.9750 | 0.2947 | 1,114 | 6 | 10.8182 | 3.9228 |

## Interpretation

The expanded basis recovered almost all planted terms, but it selected many spurious
terms and generalized much worse on held-out trajectories. Its structural F1 was also
lower. This is a negative result for the current expanded-basis STLSQ proposer, not
evidence of improvement. Increasing grammar breadth without stronger model selection
made the result worse.

The result exposes the next engineering problem: sparse model selection under highly
correlated nonlinear features. The next experiment must tune selection only on a
development split, use a genuinely held-out system family/seed family for evaluation,
and compare complexity-penalized selection or stability selection against STLSQ.
The current result must remain visible and must not be overwritten.

## Limitations

- Synthetic generator only; this does not establish performance on physical observations.
- No APEDP adjudication/referee was included in this first prototype.
- No PySR, independent SINDy implementation, or neural/LLM proposer arm was included.
- No matched wall-clock/CPU budget comparison was recorded.
- It is not evidence of frontier-model superiority or general STEM discovery.
