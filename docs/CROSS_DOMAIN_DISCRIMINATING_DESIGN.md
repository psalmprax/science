# Cross-domain discriminating experiment design

**Status:** experimental, opt-in and proposal-only.

## Purpose

This module provides one shared experiment-selection method for scientific domains whose models can predict the distribution of a future observation under competing hypotheses. It is intended for adapters in physics, chemistry, biology, materials science, QEC, engineering and other fields. Domain adapters remain responsible for constructing valid hypotheses, computing predictions, units, noise models, feasible interventions and physical constraints.

The component is not a universal simulator or a hypothesis generator. It consumes predictions supplied by a domain adapter and proposes candidate experiments.

## Method

For hypotheses \(H_1,\ldots,H_m\) with prior probabilities \(p_i\), and a candidate experiment \(a\), the adapter supplies predictive means \(\mu_i(a)\) and predictive standard deviations \(s_i(a)\). The measurement noise standard deviation is \(\sigma(a)>0\). Under the Gaussian approximation,

\[
Y\mid H_i,a \sim \mathcal{N}\left(\mu_i(a),s_i(a)^2+\sigma(a)^2\right).
\]

The selector evaluates the mutual information

\[
I(H;Y\mid a)=\sum_i p_i\int p(y\mid H_i,a)
\log\frac{p(y\mid H_i,a)}{\sum_j p_jp(y\mid H_j,a)}\,dy.
\]

The integral is evaluated deterministically using Gauss-Hermite quadrature. Candidate ranking uses \(I(H;Y\mid a)/c(a)\), where \(c(a)>0\) is a caller-supplied relative experiment cost. The unnormalised information gain remains separately reported in nats.

## API

    import numpy as np
    from apedp_dyn.experiments.discriminating_design import (
        design_discriminating_experiments,
        update_hypothesis_posterior,
    )

    means = np.array([
        [0.0, -3.0],
        [0.0,  0.0],
        [0.0,  3.0],
    ])
    design = design_discriminating_experiments(
        predictive_means=means,
        predictive_stds=np.full_like(means, 0.2),
        candidate_points=[0.0, 1.0],
        priors=[0.2, 0.5, 0.3],
        measurement_noise_std=0.2,
        candidate_ids=["baseline_measurement", "separating_measurement"],
        hypothesis_ids=["mechanism_a", "mechanism_b", "mechanism_c"],
        costs=[1.0, 1.0],
    )

    # Execute the selected experiment externally, then update model weights
    # with the actual observed value. This does not certify any hypothesis.
    posterior = update_hypothesis_posterior(
        priors=design.prior_probabilities,
        predictive_means=means[:, design.selected[0].candidate_index],
        predictive_stds=np.full(3, 0.2),
        measurement_noise_std=0.2,
        observed_value=2.8,
        hypothesis_ids=design.hypothesis_ids,
    )

## Contracts and safeguards

- **Proposal-only:** the module does not promote or adjudicate hypotheses.
- **No holdout access:** it consumes predictive summaries supplied by the caller and has no API for reading datasets or confirmation slices.
- **Explicit abstention:** if all feasible experiments have expected information gain at or below the configured floor, the result is ABSTAIN_NO_DISCRIMINATING_EXPERIMENT.
- **Uncertainty separation:** predictive model uncertainty and measurement noise are combined as variances.
- **Cost-aware but transparent:** ranking utility is EIG divided by caller-supplied relative cost; raw EIG and cost-normalised utility are both returned.
- **Reproducible:** Gauss-Hermite quadrature and stable tie-breaking are deterministic; no random search is used.
- **Multi-hypothesis:** more than two alternatives are supported. Zero-prior hypotheses are excluded from the information calculation.
- **Greedy batches:** multiple selections are ranked by marginal single-experiment EIG and constrained by Euclidean separation. This is not joint-batch EIG and does not update beliefs under hypothetical outcomes while selecting the batch.
- **Gaussian approximation:** the method is only as good as the supplied predictive distributions. Multimodal, heavy-tailed, censored, discrete, dependent or heteroscedastic observations may require another likelihood family or a domain-specific design method. The module must not be presented as universally optimal.
- **Numerical integration:** quadrature order can be increased from 8 to 128; numerical convergence should be checked when decisions depend on small EIG differences.
- **No causal guarantee:** a high-EIG intervention is only useful if the domain adapter's intervention model is valid and the intervention is physically feasible.

## Relationship to existing APEDP components

- apedp/experiment_designer.py ranks locations using posterior predictive variance divided by measurement variance. That is a useful scalar uncertainty heuristic but does not, in general, calculate mutual information between competing model identities.
- apedp_dyn/ode/active_design.py selects supported states where supplied rival ODE laws disagree. It is ODE-specific and remains separately experimental.
- apedp/cross_domain_benchmark.py provides cross-domain benchmark metadata and information-firewall declarations. This new module does not replace that adapter or the independent APEDP referees.
- This module is a reusable calculation component; integration into any default route is not proposed here.

## Validation scope

The focused tests check:
1. a three-hypothesis case where the selector chooses the measurement that separates the models;
2. abstention when all supplied models make identical predictions;
3. a Bayesian update that increases the weight of the model consistent with an observation;
4. feasibility, experiment cost and geometric diversity;
5. deterministic tie-breaking; and
6. invalid input rejection.

These are software contract tests, not evidence of better scientific discovery across real domains. A future benchmark requires an independently reviewed frozen protocol, domain-grounded predictive models, held-out tasks and equal total-cost accounting.


## Finite categorical outcomes

For experiments with a finite outcome space (for example, classification of a reaction, a binary assay, a quantum measurement result or a discrete event), use apedp_dyn/experiments/categorical_design.py. The domain adapter supplies conditional outcome probabilities P(Y | H_i, a) for each hypothesis and candidate. The module computes the finite sum for mutual information exactly up to floating-point arithmetic; it does not use a Gaussian approximation or quadrature for this path.

The categorical selector also supports priors, cost-normalised ranking, feasibility, geometric diversity and explicit abstention. The separate categorical posterior-update function consumes an observed outcome. If an observation has zero probability under every positive-prior hypothesis, the update raises instead of fabricating a posterior.

## Exact joint categorical batch design

The single-action categorical selector can rank several experiments greedily, but that is not the same as scoring the information in their joint outcome. Greedy marginal scores can reward duplicate measurements and overlook complementary measurements. Use the categorical batch module when a finite-outcome programme must choose a fixed batch before observing any of its outcomes.

The batch selector enumerates every admissible batch within explicit caps and computes the exact finite-outcome mutual information \(I(H;Y_1,\ldots,Y_k)\) from the joint likelihood. It ranks the batch by joint expected information gain divided by total relative cost, while enforcing feasibility, an optional cost budget and pairwise geometric separation. The default limits are 10,000 candidate combinations and 65,536 joint outcomes. If either limit would be exceeded, the search raises rather than silently truncating the candidate space.

**Likelihood assumption:** this API forms the batch likelihood as the product of the per-experiment likelihoods conditional on each hypothesis. The experiments must therefore be conditionally independent given each hypothesis. This is not a harmless convenience: correlated or repeated measurements can invalidate the product model. A domain adapter must justify conditional independence; correlated observations need a domain-supplied full joint likelihood, which this API does not currently accept.

After the batch is actually executed, the batch posterior updater updates weights from the observed outcome indices in log space. An impossible batch observation fails closed. The selector itself is proposal-only: it does not inspect confirmation holdouts, certify a hypothesis, or alter any default discovery route. Exactness here refers to finite summation under the supplied likelihood model, not to the validity of that model or to scientific discovery performance.

## ODE example adapter

apedp_dyn/ode/active_design_eig.py evaluates supplied rival ODE right-hand sides at caller-provided candidate states, then delegates selection to the Gaussian EIG component. With no predictive standard deviations supplied, expressions are treated as deterministic conditional on their formula and the measurement noise remains explicit. This is an opt-in proposer, not a change to the ODE route in force. It demonstrates how another domain can adapt its predictions to the shared design calculation; it does not claim the ODE adapter is superior to the existing ODE active-design selector.

## Likelihood-family boundary

The Gaussian and finite-categorical components are separate because their probability models and numerical integration differ. The Gaussian component must not be used by silently discretising or Gaussianising a multimodal, censored, heavy-tailed or dependent outcome. Such domains need a justified likelihood adapter and a separately tested information calculation.


## Sequential closed-loop sessions

For an iterative experiment programme, \`apedp_dyn/experiments/sequential_session.py\` provides Gaussian and categorical sessions. A session proposes one action, refuses to propose another while an observation is pending, accepts the actual observation, updates hypothesis weights, consumes the action, and then recomputes the next proposal over the remaining feasible actions. Both experiment-count and total relative-cost budgets are supported. Each accepted observation creates an immutable in-memory event with the prior, posterior, observation, cost and log evidence.

Example:

    from apedp_dyn.experiments.sequential_session import GaussianDiscriminationSession

    session = GaussianDiscriminationSession(
        predictive_means=[[-1.0, -3.0], [1.0, 3.0]],
        predictive_stds=0.2,
        candidate_points=[0.0, 1.0],
        priors=[0.5, 0.5],
        measurement_noise_std=0.2,
        cost_budget=3.0,
    )
    proposal = session.propose()
    # Execute proposal.selected[0] in the real domain-specific system.
    # Supply the returned measurement, not a simulated or guessed value:
    posterior = session.observe(proposal.selected[0].candidate_id, observed_value=0.1)

The current session deliberately holds each hypothesis's predictive distributions fixed while updating only model probabilities. It is suitable for finite-model discrimination with fixed predictive models. It is not a parameter-learning algorithm: when an observation changes model parameters or the predictive distributions, the caller must rebuild the session using updated, independently fitted predictions. Session history is in memory; durable experiment lineage should be recorded by the repository's existing FullLineageExperimentLedger or another governed persistence adapter.

A failed/invalid observation does not consume the pending action or change the posterior. A candidate is consumed only after a valid observation and posterior update. Session budgets count actual observations, not proposals.
