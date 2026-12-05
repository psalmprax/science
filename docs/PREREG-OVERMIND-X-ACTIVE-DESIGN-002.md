# OVERMIND-X-ACTIVE-DESIGN-002 — exploratory benchmark record

**Status:** exploratory, not preregistered. The implementation and protocol were committed after the first local run. The seed and rules are now fixed for reproduction, but the result below must not be described as a blinded confirmatory result.

## Question

When the true ODE is among two proposed rival laws, does choosing follow-up measurement states by disagreement, subject to a local support constraint, improve identification of the true law compared with (a) no follow-up measurement and (b) random follow-up states from the same supported candidate cloud?

## Scope

This is a conditional identification benchmark. The true law is guaranteed to be one of two supplied candidates. It tests whether the active selector helps distinguish those candidates. It does **not** test whether APEDP can generate the true candidate, discover a missing mechanism, recover a law from raw trajectories end-to-end, or outperform a frontier model.

The generated systems are synthetic, scalar autonomous systems. The three families are balanced as evenly as possible (11 cubic, 11 transcendental and 10 rational perturbations). Conclusions do not generalize automatically to multidimensional or real physical systems.

## Fixed procedure

- Generator seed: 20261207.
- Systems: 32, balanced across cubic, transcendental and rational perturbation families.
- Each truth is a quadratic scalar vector field a*x + b*x**2; the false rival adds one small cubic-like perturbation. Coefficients, observed-state centre and width, and perturbation strength are drawn by the fixed seeded generator in scripts/benchmark_ode_active_design_blind.py.
- Initial data: 8 observed states in a narrow interval around a nonzero centre.
- Follow-up budget: 8 additional measurements for every strategy.
- Noise levels: 1% (primary) and 5% (secondary) of the standard deviation of the true derivative on the initial observations.
- Candidate cloud: 4,096 points; standardized jitter 0.5; hard nearest-observation trust radius 0.75; minimum standardized separation 0.15.
- Strategies: baseline (initial observations only), active selection, and random selection from the same generated candidate cloud and support region.
- The same initial noise and follow-up noise draws are paired across active and random strategies. Each system has 100 noise replicates.
- Candidate choice is the lower pooled mean squared derivative-prediction error. The evaluator alone knows which candidate is true.

## Endpoints

Primary endpoint: exact candidate-identification accuracy at 1% noise. Each system is treated as one independent cluster; paired system-level accuracies are compared by a two-sided exact sign test, excluding ties.

Secondary endpoint: the same comparison at 5% noise, reported separately.

The benchmark also reports per-system results, active-to-random mean rival-gap ratio, and maximum support distance. Any active point outside the fixed trust radius is a hard failure.

## Exploratory result

The local reproduction for seed 20261207, 32 systems and 100 replicates per system returned:

| Noise | Baseline accuracy | Active accuracy | Random accuracy | Active vs random paired systems |
|---|---:|---:|---:|---:|
| 1% | 72.59% | 83.03% | 78.69% | 23 wins, 4 losses, 5 ties |
| 5% | 56.50% | 59.44% | 57.13% | 22 wins, 8 losses, 2 ties |

The corresponding two-sided exact sign-test p-values were 0.00031 at 1% and 0.0161 at 5%. The active design's mean rival-prediction gap was about 1.91 times the random design's. Its maximum observed support distance was 0.7452, below the 0.75 cutoff.

These are results of a local reproduction of the benchmark logic, not yet a GitHub Actions run. They are exploratory because the protocol was not committed before the first result was computed.

## Reproduction

Run:

    python scripts/benchmark_ode_active_design_blind.py --output active_design_002.json

The dedicated GitHub Actions workflow runs the focused tests and benchmark, then retains the JSON output as an artifact.

## Interpretation and adoption rule

The result supports active selection for this narrow conditional synthetic identification task. It does not justify changing the default ODE route. The next required experiment is end-to-end: candidate generation must be performed by APEDP, with active and random arms receiving equal measurement and compute budgets on a newly generated, independently frozen multidimensional benchmark.

A failure to reproduce the local result in CI must be recorded as a failure, not tuned away.
