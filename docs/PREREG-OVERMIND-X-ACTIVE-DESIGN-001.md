# PREREG-OVERMIND-X-ACTIVE-DESIGN-001

**Status:** frozen before the first benchmark run. Experimental; not part of the default ODE route.

## Question

Does selecting follow-up measurement states by rival-law disagreement, while penalising distance from observed support, produce more discriminating measurements than random states drawn from the same supported candidate cloud?

This tests one narrow capability: measurement selection among already-proposed rivals. It does not test discovery of a law absent from the candidate set, general scientific intelligence, or superiority to frontier models.

## Method

The implementation is apedp_dyn/ode/active_design.py.

1. Build a deterministic candidate cloud by bootstrapping observed states and adding Gaussian perturbations in per-variable standardized coordinates.
2. Reject a proposed state if its nearest-observation distance exceeds 0.75 standardized units.
3. Score each remaining state by the largest pairwise rival prediction gap divided by the known measurement standard deviation, multiplied by a Gaussian support weight.
4. Greedily select a diverse batch with minimum standardized separation 0.15.
5. The control selects from the identical candidate cloud and support region without looking at rival predictions.

All random seeds, cloud size, trust radius, jitter and separation are fixed in the script and tests. No benchmark outcome is used to tune them.

## Frozen smoke benchmark

The known-truth fixture uses observed states uniformly spanning [-0.15, 0.15], two rivals f1(x)=x and f2(x)=x^3, measurement standard deviation 0.03, three selected points, 4,096 candidate states, and seed 17. The expected direction is that the active batch has a larger mean absolute rival gap than the matched random batch. This is a software/algorithm smoke test, not a blind scientific-discovery result.

## Decision rule

- If the active batch does not exceed the matched random batch on the frozen fixture, do not integrate this selector into the ODE route.
- If it does, retain it as an experimental measurement proposer only. A separate preregistered multi-system blind run is required before route adoption.
- Any failure to stay inside the support region, reproducibility failure, or invalid-input acceptance is a test failure.

## Limitations

The candidate set is assumed to contain the relevant rivals. The selector cannot invent a missing mechanism. A local support penalty reduces but does not eliminate model misspecification. The current benchmark is one-dimensional and deliberately small; it provides no evidence of cross-domain transfer or frontier-model superiority.
