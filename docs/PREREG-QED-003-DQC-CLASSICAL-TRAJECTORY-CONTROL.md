# PREREG-QED-003-DQC-CLASSICAL-TRAJECTORY-CONTROL

Status: frozen protocol; confirmatory benchmark to run after this file is committed  
Version: 1.0  
Frozen date: 2026-12-05

## Question

Does a small differentiable quantum-circuit (DQC) trajectory model improve governing-equation recovery over a matched-capacity classical random-Fourier-feature (RFF) trajectory model when both use identical trajectory inputs, analytic derivative order, symbolic support distillation, observed-data coefficient refitting, fit budgets and APEDP adjudication?

The DQC is run by APEDP's exact classical statevector simulator. This tests a circuit parameterisation, not a quantum-hardware run and not BQP or quantum advantage.

## Compared pipelines

All models receive complete ordered development trajectories only. They fit position x(t; x0, v0), derive velocity and acceleration analytically, and send the resulting (x, v) states and acceleration to the same Boolean-GP support distiller. The selected symbolic support is refitted against the original observed development acceleration using one reserved objective fit. Every resulting equation is adjudicated by the same APEDP QED referee.

- DQC trajectory: 3 input qubits, depth 2, 6 trainable circuit rotation angles and an affine output readout (2 parameters): 8 fitted parameters total. Training steps 16, batch size 32, exact parameter-shift derivatives.
- RFF trajectory control: 7 fixed random Fourier features with 7 fitted readout weights and one intercept: 8 fitted parameters total. Gaussian frequencies and phases are seeded and fixed; ridge regression fits the readout. Velocity and acceleration are analytic derivatives of the same feature expansion.
- Direct Boolean GP: common support distiller applied directly to noisy/smoothed measured derivatives.
- Random restart: existing classical hill-climbing support proposer on the same observed objective.
- MMLM QED V2: sparse cubic HUBO, simulated QAOA, Koopman angle warm-start and one-for-one exchange search.

The two trajectory models share trajectory count, length, (time, initial position, initial velocity) inputs, data, derivative target, Boolean-GP distiller, objective-fit budget, final observed-data refit and APEDP referee. Their learned parameter counts are equal. Their overall compute is not equal: statevector evaluations, RFF feature evaluations, wall time and fit usage are reported separately.

## New independent system family

Eighteen deterministic synthetic systems are generated: six dynamical equation families with three distinct coefficient settings each. All planted terms fit the fixed ten-term library, so this is a controlled representation/optimisation comparison, not an unseen-grammar discovery claim.

- Linear damped oscillator: x' = v; v' = a x + b v.
- Duffing restoring force: x' = v; v' = a x + b v + c x^3.
- Pendulum restoring force: x' = v; v' = a sin(x) + b v.
- Cubic velocity drag: x' = v; v' = a x + b v + c v^3.
- State-dependent cross damping: x' = v; v' = a x + b v + c x v.
- Biased oscillator: x' = v; v' = d + a x + b v.

Coefficient settings, data seeds, development initial conditions, and holdout initial conditions are frozen in the runner. They differ from QED-002's seed family and initial conditions.

## Observation protocol

Each trajectory contains 240 samples at dt=0.015. Four development trajectories per system use distinct initial conditions, and one independent holdout trajectory uses a fifth initial condition. Independent Gaussian observation noise with standard deviation 0.15% of each coordinate's development-state scale is added to position and velocity. A Savitzky-Golay filter (window 21, polynomial order 3) computes velocity and acceleration targets separately within each trajectory; smoothing never crosses a segment boundary.

No holdout state, derivative, initial condition, truth support, or generating coefficient is passed to a proposer. The referee integrates the proposed equation from the holdout initial state.

## Identifiability and eligibility

The exhaustive 2^10 development-only support sweep checks that the planted support is the unique penalised optimum and has a positive margin over the runner-up. The oracle is outside proposer budgets and is available only to the evaluator. Ineligible systems remain in the output with their oracle explanation and are not counted as proposer failures.

The multi-family comparison gate requires at least 75% of requested systems to be eligible and at least two eligible systems per family.

## Budgets, seeds and thresholds

- Objective-fit cap: 64 distinct supports per proposer.
- Search seeds: 101 and 202.
- DQC: 3 qubits, depth 2, 16 training steps, batch size 32.
- RFF: 7 features, gamma 0.75, ridge 1e-4.
- RFF trainable readout parameters: 8. DQC trainable circuit angles plus affine output readout: 8.
- APEDP referee: 200 residual-bootstrap draws and 16 stability refits.
- Symbolic model selection uses only development trajectories. No parameter or threshold is tuned on holdout data.

The primary outcome is referee status VALID and exact support recovery. Full five-check certificates are reported separately. An accurate but structurally different equation is ALTERNATIVE, not a successful symbolic discovery. Abstentions are separate.

## Statistical analysis

The primary paired unit is the generated system, not an individual trajectory or search-seed repeat. For each system, each method's success rate is averaged across the two search seeds. A system is a win/loss/tie for DQC versus a comparator according to which rate is larger. Exact one-sided sign/binomial tests are reported with Holm correction across the four comparators.

Report per-system and per-family recovery, forward validity, complete five-check certificates, alternatives, invalids, abstentions, support formulas, coefficient errors, trajectory RMSE diagnostics, objective fits, statevector evaluations, model parameter counts and wall-clock time.

A DQC superiority statement requires a positive DQC-versus-RFF paired effect and Holm-adjusted p<0.05, while not having higher false/alternative outcomes. No result is extrapolated to unseen mechanisms or physical systems.

## Evidence limits

DQC statevector and parameter-shift calculations are exact for the declared circuit, but are executed classically. RFF is a transparent classical feature-map control, not a claim that one model class exhausts classical function approximation. A DQC win over this control would motivate stronger classical baselines and an external replication; it would not prove quantum advantage or P=BQP.

QED-001 and QED-002 remain historical records. QED-003 neither overwrites nor pools their results.
