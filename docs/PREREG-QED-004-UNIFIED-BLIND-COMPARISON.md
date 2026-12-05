# PREREG-QED-004-UNIFIED-BLIND-COMPARISON

Status: frozen protocol; confirmatory benchmark to run after this file is committed  
Version: 1.0  
Frozen date: 2026-12-05

## Questions

1. Does conditional-residual MMLM QED V3 recover more exact governing-equation supports than the prespecified genetic-algorithm baseline under the same distinct-support-fit budget?
2. Does derivative-supervised DQC trajectory fitting improve equation recovery over a matched-capacity derivative-supervised random-Fourier-feature (RFF) control?
3. Does derivative supervision help DQC and RFF relative to their own position-only versions?

The DQC is executed by APEDP's exact classical statevector backend. This is a comparison of model parameterisations and training objectives, not a quantum-hardware experiment and not evidence of quantum advantage.

## Proposer isolation

The evaluator constructs the complete synthetic DiscoveryTask and retains it. Before any proposer call, the runner creates a detached DevelopmentOnlyTask view. That view contains only:

- an opaque problem identifier;
- the fixed public term library;
- copied, read-only development state observations and measured development target;
- time step, complexity penalty and objective-fit budget.

It does not contain holdout states/targets, planted support/coefficients, task seed, generating-family name, derivation, or a reference to the original evaluator task. Every proposer is called with this view. Only after a proposer returns does the evaluator pass its private full task to the APEDP referee.

The DTO is an API/data-transfer boundary, not an operating-system security boundary against malicious Python executing in the same interpreter. Any untrusted executable proposer must run in a separate process/container with only a serialized development DTO. This protocol does not claim process-level containment.

## Compared proposer arms

- MMLM QED V1: original sparse HUBO/QAOA proposer.
- MMLM QED V2: bounded one-for-one exchange refinement.
- MMLM QED V3: V2 plus Frisch-Waugh-Lovell conditional-residual screening.
- Boolean GP, random restart and genetic algorithm classical symbolic-support controls.
- DQC position-only trajectory model.
- DQC physics-informed trajectory model, jointly fitted against observed position, velocity and acceleration using exact parameter-shift derivatives.
- RFF position-only trajectory model.
- RFF physics-informed trajectory model, jointly fitted against the same three observed channels using analytic feature derivatives.

All arms share the same development observations, public ten-term library, 64-fit objective budget and APEDP evaluator. The DQC and RFF models each have eight trainable readout/circuit parameters: six DQC rotation angles plus affine scale/bias, versus seven RFF readout weights plus intercept. RFF frequencies and phases are fixed after seeding. Parameter-count matching does not imply equal computational work.

## Independent synthetic systems

Eighteen deterministic synthetic systems are generated: six dynamical equation families, with three coefficient settings per family. These are fresh data seeds and initial conditions, independent of the earlier QED-002 / QED-003 datasets.

- Linear damped oscillator: x' = v; v' = a x + b v.
- Duffing restoring force: x' = v; v' = a x + b v + c x^3.
- Pendulum restoring force: x' = v; v' = a sin(x) + b v.
- Cubic velocity drag: x' = v; v' = a x + b v + c v^3.
- State-dependent cross damping: x' = v; v' = a x + b v + c x v.
- Biased oscillator: x' = v; v' = d + a x + b v.

All planted terms are represented in the fixed ten-term oscillator library. This is a controlled in-grammar recovery/search comparison, not out-of-grammar mechanism discovery.

## Observation protocol

Each trajectory contains 240 samples at dt=0.015. Four development trajectories per system use the frozen development initial conditions; a fifth, independent initial condition generates the holdout trajectory. Independent Gaussian observation noise with standard deviation 0.15% of each coordinate's pooled development scale is added to position and velocity. A Savitzky-Golay filter (window 21, polynomial order 3) computes the acceleration target separately within each trajectory; smoothing never crosses a segment boundary.

Position-only trajectory models fit position and derive velocity/acceleration analytically. Physics-informed trajectory models jointly fit observed position, observed velocity and the measured development acceleration target. Symbolic support is distilled from each model's predicted state/acceleration trajectories; final coefficients are refitted against the original observed development acceleration using one reserved objective fit.

No proposer receives the holdout trajectory or generating equation. The evaluator integrates each proposed equation from the holdout initial condition and independently adjudicates the result.

## Identifiability and eligibility

Before any proposer is run, the evaluator exhaustively evaluates all 2^10 supports using development rows only. A case is eligible only when the planted support is the unique penalised optimum and has a positive margin over the runner-up. The exhaustive oracle is evaluator-only and does not count against proposer budgets.

The benchmark gate requires at least 75% of requested systems to be eligible and at least two eligible systems per equation family. Ineligible cases remain in the raw record with their oracle explanation and are not scored as proposer failures.

## Budgets, seeds and thresholds

- Data seed base: 20401207, with deterministic family and coefficient offsets.
- Search seeds: 101 and 202.
- Distinct objective-fit cap: 64 per proposer run.
- DQC: 3 qubits, depth 2, 16 training steps, batch size 32.
- RFF: 7 features, gamma 0.75, ridge 1e-4.
- DQC trainable parameters: 8. RFF trainable parameters: 8.
- APEDP referee: 200 residual-bootstrap draws and 16 stability refits.
- Model fitting, statevector evaluations, RFF feature rows, objective fits and wall-clock time are reported separately. Equal fit limits are not described as equal compute.

The primary outcome is APEDP status VALID and exact planted-support recovery. Full five-check certificates, alternatives, invalids, abstentions, coefficients, holdout R2, training diagnostics and compute are reported separately.

## Statistical analysis

The inferential unit is the equation family (six units), not the individual trajectory, search seed or coefficient setting. Within each generated system, success is averaged over the two search seeds; within each family, system-level rates are averaged over its eligible coefficient settings.

Three prespecified primary comparisons are tested using one-sided exact paired sign/binomial tests over non-tied family differences:
1. DQC physics-informed versus RFF physics-informed.
2. MMLM QED V3 versus MMLM QED V2 (the incremental effect of conditional-residual screening).
3. MMLM QED V3 versus genetic algorithm (the competitive classical search control).

Holm correction is applied across these three primary hypotheses. Secondary comparisons (physics-informed versus position-only within DQC and RFF, DQC physics-informed versus MMLM V3, and MMLM V3 versus Boolean GP) are reported with a separate Holm correction. Each superiority claim additionally requires more family wins than losses; for DQC, the invalid/alternative rate must not exceed the RFF control's rate. If the identifiability gate fails or the paired analysis is incomplete, no superiority claim is made.

Six independent family units provide limited statistical power. The exact family-level paired results and effect sizes must be reported; coefficient variants must not be presented as 18 independent equation families.

## Reproducibility and evidence limits

The runner hashes its frozen protocol and source files into the raw JSON record. It records per-system/per-arm/per-seed results, adjudication checks, objective fits, model diagnostics and runtime.

A positive result is limited to these six synthetic, in-grammar families. It does not show general STEM/finance discovery, real-world physical-system discovery, out-of-grammar discovery, quantum advantage or P != BQP. QED-001, QED-002 and QED-003 records remain historical and are not pooled with QED-004.

## Frozen source files

The runner records SHA-256 hashes for the protocol, development-only DTO, RFF and DQC implementations, proposer/search/referee/objective/task modules, and benchmark runner.
