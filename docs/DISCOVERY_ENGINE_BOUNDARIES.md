# Discovery Engine Boundaries

APEDP contains several discovery surfaces. They are complementary, not interchangeable.

| Surface | Primary role | Use when |
|---|---|---|
| `MultiVariableSRE` | Physics-aware evolutionary symbolic regression with dimensional filtering, guided seeds, parameter fitting, and Pareto tracking | A bounded symbolic search over registered variables is required |
| `SymbolicRegressor` | Legacy tournament/crossover symbolic regression | Backward compatibility with the older API is required |
| `sparse_select_terms` | Deterministic feature-library prefilter using BIC or Lasso | A fast sparse initialization is needed before symbolic search |
| `NeuralDiscoveryEngine` | Neural surrogate, uncertainty, relevance, and surrogate distillation | The data is high-dimensional or a neural proposal/relevance stage is useful |
| `HypothesisComposer` | Data-free theoretical candidate composition | Generating speculative priors, not validating laws |
| `hybrid_discover` | Orchestrates probes, priors, bounded GP, and assurance reporting | A complete bounded discovery workflow is needed |
| `run_adaptive_discovery` | Stateful controller-managed `MultiVariableSRE` search | Search policy should react to telemetry during evolution |
| `DifferentiableQuantumTrajectoryCandidateProposer` | Circuit-parameterized trajectory model; exact parameter-shift derivatives; Boolean-GP law distillation | Complete ordered two-state position/velocity trajectories, explicit trajectory count/length, and measured derivative pairs are available |
| RandomFourierTrajectoryEquationProposer | Matched-capacity classical trajectory function model with analytic derivatives and shared symbolic distillation | Classical control for DQC trajectory proposals on complete, explicitly segmented two-state trajectories |

## Authority rules

1. `MultiVariableSRE` is the canonical data-driven symbolic search engine.
2. `SymbolicRegressor` remains legacy and should not receive new capabilities unless a compatibility bug requires it.
3. Neural outputs are proposals, relevance signals, or surrogate approximations. They do not bypass dimensional, domain, holdout, or falsification gates.
4. `HypothesisComposer` outputs theoretical specifications. Its score is not evidence of truth.
5. `run_adaptive_discovery` changes search policy only. It cannot override scientific refusal gates.
6. `LocalSearchController` escalates rather than repeating itself: a stall past `stagnation_limit` first widens the grammar, and only once it reaches `stagnation_limit * LocalSearchController.ESCALATION_FACTOR` does it emit `STOP_STAGNATION`. An incumbent score that is missing or NaN yields `HUMAN_REVIEW`, because no rung of the policy can be evaluated against a score that does not exist. A stopped search reports the reason in `AdaptiveSearchResult.stopped_reason`; `None` means the search was still making progress, not that stopping was unreachable.
7. `JevCompatibleBackend` is optional. Local fallback decisions are recorded explicitly, and no network service is required.

## Evidence status

A module test demonstrates executable behavior. It does not establish the benchmark claims in the neural discovery plan. Claims about SRBench recovery, calibration, OOD AUROC, label savings, or physical truth require a measured report produced from independent datasets.

## Differentiable-circuit evidence boundary

The trajectory DQC proposer is a **classically simulated statevector** model. Its parameter-shift derivatives are exact for the declared rotation gates and circuit, but this does not imply quantum hardware execution, quantum advantage, or global equation-discovery capability. It requires explicitly segmented trajectories; the adapter refuses to infer boundaries or synthesize missing derivative inputs. Its circuit-fitting work (statevector evaluations, circuit resources and wall time) is reported separately from the symbolic objective-fit budget. A matched classical function-approximation and symbolic-distillation control is required before attributing gains to the circuit representation.

## Matched-capacity trajectory model comparison

The random-Fourier trajectory model in apedp_mmlm.classical_qed is an explicit classical control for the small DQC trajectory ansatz. With seven Fourier features it fits seven output weights plus one intercept, matching the DQC model's six trainable circuit angles plus output scale and bias. The frequencies and phases are fixed from a recorded seed. Both models derive velocity and acceleration analytically, share the same symbolic support distiller, and refit final coefficients against the original observed development acceleration. Parameter count is matched, but execution work is not: statevector evaluations, feature evaluations and wall time remain separate. A single RFF model is a transparent comparator, not an exhaustive classical baseline.
