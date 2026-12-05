# RESULT-OVERMIND-X-MODEL-SELECTION-003

Status: successful first frozen CI execution.
Protocol: PREREG-OVERMIND-X-MODEL-SELECTION-003.
Revision evaluated: `2681dd02d833b14e09cdae51d5ae09dddd69514b`.
Workflow: https://github.com/psalmprax/science/actions/runs/47507292090
Artifact: https://github.com/psalmprax/science/actions/runs/47507292090/artifacts/15926664975

## Held-out result

Thresholds were selected on 24 development systems (seed 20261206) using
leave-one-trajectory-out validation. The selected polynomial threshold was
0.08; the selected expanded-basis threshold was 0.02. Evaluation used a
separate coefficient/initial-condition seed family (20270203), 24 systems,
eight training trajectories and eight independent held-out trajectories per
system. Every learner received the same noisy training trajectories.

| Method | Precision | Recall | F1 | False terms | Missed terms | Mean held-out RHS relative error | Relative coefficient error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Polynomial STLSQ, CV threshold | 75.56% | 56.67% | 64.76% | 44 | 104 | 18.72% | 31.08% |
| Expanded STLSQ, fixed 0.02 | 97.90% | 97.08% | 97.49% | 5 | 7 | 1.002% | 3.035% |
| Expanded STLSQ, CV threshold | 97.90% | 97.08% | 97.49% | 5 | 7 | 1.002% | 3.035% |
| Expanded stability selection | 99.55% | 91.67% | 95.44% | 1 | 20 | 3.86% | 8.49% |

The stability arm required 216 least-squares fits versus 24 for each single-fit
arm. Its measured elapsed time was about 1.10 seconds versus 0.78 seconds for
the expanded single-fit arm on the GitHub runner. These timings are machine-
and runner-specific, not a matched-compute claim.

## Interpretation

This is a substantial improvement over version 002. The two expanded single-fit
arms recover nearly all planted terms and achieve about 1% held-out RHS error.
The stability arm trades some recall and prediction accuracy for fewer false
terms: one false term across the evaluated systems, with 91.7% recall.

For an abstention-first referee, the stability arm is a plausible conservative
candidate generator, while the expanded CV arm is a higher-recall candidate
generator. Neither should be promoted as a scientific law solely from this
benchmark; the production APEDP adjudication stage still needs to test them on
independent trajectory evidence.

## What this result does and does not establish

It establishes recovery on a finite synthetic family whose generating
mechanisms are represented in the supplied feature grammar. The held-out
systems use new coefficients and initial conditions, but the same equation
templates. This is not an out-of-grammar mechanism-discovery test, not a
comparison against PySR or an independent SINDy implementation, and not
evidence of superiority over frontier models or broad STEM discovery.

The preceding v2 negative result remains preserved in
`docs/RESULT-OVERMIND-X-MODEL-SELECTION-002.md`: under weak excitation and
L2 scaling, the expanded basis selected over a thousand false terms. Version
003 changed the experimental conditions and scaling under a new frozen
protocol; it does not erase the v2 failure.
