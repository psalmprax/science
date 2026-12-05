# PREREG-QED-003 — conditional-residual MMLM equation discovery

**Status:** frozen confirmatory benchmark, version 1.0  
**Date:** 2026-12-05  
**Scope:** multi-family synthetic ODE system identification, fixed finite equation library

## 1. Question

Does MMLM QED V3's conditional-residual feature screen improve symbolic equation recovery over the prior MMLM QED V1/V2 configurations and leading classical support-search controls?

The hypothesis is specific: singleton-score screening can miss a term whose value appears only after conditioning on existing terms. V3 uses Frisch–Waugh–Lovell partial residualisation to rank missing terms conditional on the incumbent support, then evaluates the resulting supports using the shared real objective and APEDP referee.

## 2. Hypotheses

- **H1 primary:** V3 improves the rate of strict five-check discoveries over V2 on fresh generated systems.
- **H2:** V3 improves at least one family with a conditional nonlinear mechanism (Duffing, cubic drag or cross damping) without increasing false/alternative support outcomes on the aggregate.
- **H3:** V3's strict-success rate is not lower than the leading fixed classical controls (random restart, Boolean GP and genetic algorithm).
- **H4 resource:** V3's matrix-screen work and objective-fit usage are reported separately from wall time. The screen is not described as free computation.

A superiority statement requires a positive system-level paired effect and Holm-adjusted one-sided exact sign-test p<0.05. Search seeds are averaged inside each generated system; systems, not repeated searches, are the statistical unit.

## 3. Fresh systems

There are six dimensionless two-state ODE families with three coefficient settings each (18 systems):
- harmonic restoring force with linear damping;
- Duffing restoring force with cubic position term;
- pendulum-like sine restoring force;
- cubic velocity drag;
- state-dependent cross damping;
- biased oscillator.

The fixed ten-term library is exactly 1, x, v, x², v², xv, x³, v³, sin(x), sin(v). Each planted term is therefore representable. This is a finite-grammar system-identification benchmark, not an unknown-grammar discovery benchmark.

The system coefficients, development initial conditions, holdout initial conditions, noise seeds, and search seeds are frozen in the runner. They differ from QED-002's seed family and initial-condition setup. Each system has four development trajectories and one separate holdout trajectory of 240 rows. Observation noise is added independently to both states, and a fixed Savitzky–Golay derivative estimator (window 21, order 3) is applied per trajectory before concatenation.

## 4. Proposers and resource accounting

Six arms are compared:
- classical random_restart;
- classical boolean_gp;
- classical genetic_algorithm;
- MMLM QED V1 (sparse cubic HUBO + Koopman-assisted QAOA);
- MMLM QED V2 (V1 plus one-for-one exchange);
- MMLM QED V3 (V2 plus conditional residual screening).

Every arm receives a fresh shared SupportObjective with at most 64 distinct objective fits. Each result records its actual fit count and wall time. V3 additionally records every conditional probe, residualisation solve, degenerate feature, screened support and real-objective fit used to verify it. A matched objective-fit cap is not described as matched total compute.

V1 and V2 code paths remain unchanged; V3 is a new proposer configuration.

## 5. Identifiability and adjudication

Before proposer execution, an exhaustive development-only sweep over all 2^10 supports checks whether the planted support is the unique penalised optimum and has a positive runner-up margin. Ineligible systems are retained in the record but do not count as proposer failures.

The eligibility gate requires at least 75% of requested systems and at least two eligible systems in each family.

The same APEDP QED referee grades every candidate on the untouched holdout. The strict primary endpoint requires:
1. VALID status;
2. exact planted support;
3. all five checks passing: structure, forward prediction, coefficient interval coverage, parameter stability and ablation separability.

The historical VALID plus exact-support endpoint is retained as a secondary outcome so comparisons with QED-002 remain possible. A different but predictive equation is ALTERNATIVE, not a discovery.

## 6. Statistics and outputs

Paired V3 comparisons are system-level, after averaging the two search-seed strict outcomes within each system. Each baseline gets an exact one-sided sign test over discordant systems; Holm correction covers all five baselines.

The raw JSON includes protocol and code hashes, every system's oracle sweep and eligibility, all candidate formula/support/coefficient outputs, all five referee checks, conditional-screen attribution, fit usage, runtime, per-family summaries, paired-system statistics and limitations. The CI artifact is retained.

## 7. Integrity and interpretation

This experiment tests six known synthetic ODE families in a fixed grammar. It does not show general scientific discovery, out-of-grammar mechanism discovery, real experimental physics, a quantum hardware run, quantum advantage, or superiority over Claude/frontier LLMs. QED-001 and QED-002 results remain historical and unchanged. V3 will be considered for further use only on the evidence from this fresh protocol; the post-hoc V2 diagnostic is not confirmatory.
