# PREREG-DQC-QED-001 — differentiable-circuit trajectory equation discovery

**Status:** frozen confirmatory benchmark protocol, version 1.0  
**Frozen date:** 2026-12-05  
**Scope:** two-state synthetic ODEs; fresh coefficient settings, data seeds and initial conditions relative to QED-002

## 1. Question

Does the DQC trajectory proposer, which learns position trajectories with a differentiable quantum-circuit function and obtains first/second derivatives through analytic parameter-shift rules, improve equation discovery over a classical random-Fourier trajectory model and direct symbolic-search proposers?

The DQC circuit is executed with APEDP's exact classical statevector backend. This is a comparison of function-model representations and equation-search pipelines, not quantum hardware, not BQP execution evidence, and not a quantum-advantage experiment.

## 2. Systems

Six two-state ODE families are evaluated with three coefficient settings each: harmonic, Duffing, pendulum-like, cubic velocity drag, cross damping, and biased oscillator. The term library is fixed to the ten QED terms {1, x, v, x², v², xv, x³, v³, sin(x), sin(v)}. Every planted term is therefore representable. The benchmark does not test out-of-library mechanisms.

There are 18 requested systems. Each uses four independent development trajectories and one separate holdout trajectory, each with 240 rows. Development and holdout initial conditions, coefficients, noise seeds, and search seeds are fixed in the runner. These values are not copied from QED-002's inspected data split. Observation noise is added independently to position and velocity. Development acceleration labels use a per-trajectory Savitzky-Golay derivative (window 21, polynomial order 3); smoothing does not cross trajectory boundaries.

## 3. Proposers

The arms are:
- random_restart, boolean_gp, genetic_algorithm;
- MMLM sparse-HUBO/QAOA V1 and one-for-one exchange V2;
- dqc_trajectory: DQC learns x(t; x0, v0), then analytic parameter shifts produce dx/dt and d²x/dt²; Boolean-GP distils acceleration support; final coefficients are refitted against observed development acceleration;
- classical_fourier_trajectory: a fixed random-Fourier-feature regression of the same x(t; x0, v0) inputs, with closed-form analytic first/second time derivatives, the same Boolean-GP distillation, and the same observed-data coefficient refit.

The Fourier model is a transparent classical function-approximation control, not a claim to be the strongest possible classical neural model. The direct symbolic arms are retained to compare the value of trajectory-function modelling against direct equation search.

## 4. Budget and compute accounting

Every arm receives 64 distinct real-objective support fits, including one reserved final coefficient refit for both trajectory models. A fit budget does not equalise all computation. The record therefore separately captures objective fits, classical wall time, DQC statevector evaluations, DQC circuit depth/width/gate counts, and Fourier feature operations. No circuit is described as running on quantum hardware.

DQC parameters are fixed at 3 qubits, depth 2, 30 training steps, batch size 64 and learning rate 0.04. The classical Fourier control uses 64 random cosine features with a fixed ridge penalty. No holdout-based tuning is allowed.

## 5. Identifiability and referee

Before running any proposer, the evaluator exhaustively scores all 2^10 supports on development rows. A system is eligible only when the planted support is the unique development optimum and the oracle's runner-up margin is positive. Ineligible systems remain in the record and are not counted as proposer failures. The benchmark-level identifiability gate requires at least 75% of requested systems and at least two eligible systems per family.

The APEDP referee receives each candidate and the untouched holdout. It records all five checks: structural recovery, forward prediction, coefficient interval coverage, parameter stability and ablation separability.

**Strict primary success** requires all of:
1. referee status VALID;
2. exact recovery of the planted symbolic support;
3. all five referee checks passed.

A secondary, less strict VALID + exact-support endpoint is also reported for continuity with QED-002. It must not be presented as the full discovery certificate.

## 6. Statistics

Search seeds are repeated measurements within a generated system. For each proposer, primary success is averaged over search seeds within each generated system. Paired sign tests use the generated system as the independent unit, never the individual search run. One-sided exact binomial p-values compare DQC against every other arm, with Holm correction across all comparisons.

The result includes family-specific strict-success counts, secondary endpoint counts, full five-check certificates, abstentions, alternatives, invalids, objective fits, runtime, DQC statevector evaluations, Fourier operation counts, and all per-run referee checks.

## 7. Integrity and interpretation

The exact protocol and implementation hashes, data/search seeds, oracle sweeps, candidate equations and coefficients, all referee checks and raw resource counters are retained in a machine-readable artifact. QED-001 and QED-002 remain separate historical records. A successful result here would establish a scoped synthetic-ODE result only; it would not establish unknown-grammar discovery, real-world physical discovery, a BQP algorithm, or P != BQP.
