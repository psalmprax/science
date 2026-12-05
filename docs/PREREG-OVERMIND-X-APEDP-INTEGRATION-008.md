# PREREG-OVERMIND-X-APEDP-INTEGRATION-008

Status: frozen in source control before the dedicated evaluation workflow is run.
Classification: fresh-seed synthetic integration replication; not a claim of out-of-grammar scientific discovery.

## Question

Does the existing APEDP ODE adjudication and forward-validation route retain
low false-promotion behavior while producing a useful number of complete,
forward-valid systems when supplied with candidates from the v3 expanded-CV
and expanded-stability generators on a new held-out coefficient seed family?

This is a replication of the existing v3-to-APEDP integration experiment on
a new held-out seed family. It does not introduce or change a production
adjudication rule.

## Frozen data partitions

- Development seed: 20261206, 24 systems by default. This family is used
  only by the existing v3 leave-one-trajectory-out threshold tuner.
- Held-out seed: 20281205, 24 systems.
- A repository code search for 20281205 returned no existing occurrence
  when this protocol was frozen.
- Each held-out system has eight noisy training trajectories, four separate
  noisy confirmation trajectories, and four untouched noiseless forward-test
  trajectories.
- The three partitions use independent initial-condition seed offsets.
  The candidate training fit sees only the training trajectories; APEDP
  confirmation sees only confirmation trajectories; the forward audit sees
  only forward-test trajectories.
- Held-out coefficients are generated from the held-out seed family and are
  not used by development threshold tuning.

The held-out seed must not be changed after the first evaluation. Any
generator, threshold, endpoint, or seed change requires a new protocol
version and a new seed family.

## Candidate generation and route

Two methods are frozen:

1. expanded_cv: v3 expanded STLSQ with threshold chosen by development-only
   leave-one-trajectory-out tuning.
2. expanded_stability: the same v3 expanded basis, with eight
   leave-one-trajectory-out fits and a 75% support-frequency cutoff.

The exact candidate formulas and SHA-256 digest are retained per system.
Both methods are passed through the existing APEDP route_in_force component
adjudication, including its sparse-polynomial proposer, fit guard, contrast
confirmation, and precision pruning. Complete reported fields are integrated
on the untouched forward trajectories.

No PySR search is invoked. Candidate generation is performed by the external
v3 proposer; this protocol evaluates the APEDP adjudication and forward-test
stages given those candidate equations.

## Primary outcomes

For each method, report:

- Candidate structural precision, recall and F1.
- Number of APEDP-reported components and abstentions.
- Component false promotions: reported components with more than 5% relative
  RHS error on untouched forward-test states.
- Number of held-out systems with one or more false component promotions.
- Complete fields, forward passes, forward rejects, and incomplete-field
  abstentions.
- Mean forward state R² among complete fields.
- Per-system formula strings, digests, APEDP actions and error records.

The independent unit for the 95% exact Clopper-Pearson confidence interval
on the false-promotion-system rate is the held-out system, not an individual
component. Report the interval even when zero false-promotion systems occur.
Zero observed events in 24 systems do not prove a zero population false-promotion rate.

## Frozen decision rule

Both candidate methods must satisfy all of the following:

1. Zero reported component laws with relative RHS error greater than 5%.
2. Zero systems containing a false component promotion.
3. Zero complete-field forward rejects.
4. At least 8 of the 24 held-out systems must produce complete fields.
5. Every held-out system must be accounted for as either complete or
   incomplete-field abstention.
6. All 24 candidate formula records must have valid SHA-256 digests.

The minimum of eight complete fields is a predeclared coverage floor to
prevent an always-abstain route from passing on safety alone. It is not a
claim that 8/24 coverage is sufficient for deployment.

Overall PASS requires both methods to satisfy every condition. Any
condition failure yields FAIL; no endpoint or threshold is relaxed after
seeing the result.

## Reporting boundary

This is a synthetic finite-grammar study. The generator's mechanisms are
represented in the feature library. It does not test discovery of unknown
mechanism families, real experimental measurements, APEDP's own PySR search,
or superiority over PySR, independent SINDy, Claude, or frontier LLMs.
A positive result would support only this specific synthetic integration
setting.

No default ODE route, production acceptance threshold, or frozen governance
specification may be modified based on this experiment.
