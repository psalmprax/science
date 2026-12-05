# APEDP / MMLM / QED systems audit — 2026-12-05

## Executive assessment

The repository has several technically substantive components, but they currently provide three different kinds of evidence that must not be merged:

1. **Quantum circuit compilation and verification:** APEDP-VQC contains a circuit IR, exact statevector/stabilizer paths, Clifford synthesis/rewriting, compilation and verifiers. These are engineering and verification capabilities.
2. **Quantum-inspired equation search:** QED-001 and QED-002 test QAOA/HUBO selection over a fixed finite equation library. Both have negative results for their tested QAOA proposers relative to leading classical search.
3. **Differentiable quantum-circuit equation models:** apedp_mmlm/differentiable_qed.py introduces trainable circuit expectation models, parameter-shift derivatives, trajectory regression and symbolic distillation. This is the closest current subsystem to QMoD-style equation discovery, but before this protocol there was no independent multi-system comparison against a classical function-model control.

These are not interchangeable. In particular, a classical statevector simulation of a small parameterized circuit is not a BQP computation and cannot demonstrate quantum advantage.

## Findings, ranked by scientific impact

### P0 — The equation-discovery results do not yet demonstrate a quantum advantage

QED-001's dense QAOA arm recovered 1/3 at 256 fits and 0/3 at 64; classical proposers performed better. QED-002's sparse-HUBO/Koopman-QAOA V1 recovered 10/36 primary VALID + exact-support blocks, versus 25/36 for random restart and Boolean GP and 22/36 for the genetic algorithm. Its full five-check certificates were 9/36. There were zero generated systems where MMLM succeeded while every classical proposer failed. These are negative results for the tested configurations, not evidence that all quantum approaches fail.

QED-002's per-fit budget did not equalise total compute. Its recorded MMLM wall time was about 30.7 ms per run, versus about 4.8 ms for random restart and 27.2 ms for Boolean GP. QAOA was statevector-simulated classically. Keep this explicit.

### P0 — VALID is not identical to a complete five-check discovery certificate

apedp_dyn/qed/referee.py intentionally sets the status from exact structural recovery plus held-out forward prediction. Coefficient interval coverage, parameter stability and ablation separability are still reported as independent checks; they do not currently block the VALID status. This is useful diagnostically but makes VALID + recovered too weak to serve as the strictest scientific success definition.

The new DQC-QED-001 protocol therefore defines strict success as VALID, exact support and all five checks passed, while retaining the historical VALID + exact support endpoint for comparison. This audit does not silently change the canonical referee status semantics.

### P0 — DQC uses classical statevector execution today

DifferentiableQuantumFunction builds the canonical VQC circuit IR and executes it through StatevectorBackend. Its input first- and second-derivative parameter-shift identities are tested against external finite differences. This is a valid analytic derivative mechanism for the declared circuit, but it is classically simulated. The statevector evaluation count, circuit depth, qubit count and gate resources must be disclosed. It is not hardware evidence or a BQP runtime.

### P1 — DQC's scientific opportunity and remaining weakness

The trajectory proposer learns x(t; x0, v0) from development trajectories, differentiates its learned circuit function analytically, distils an acceleration law from the predicted (x,v) trajectory and refits coefficients on observed development acceleration. This is a coherent proposer/referee-separated workflow.

Its current limitations are:
- small fixed re-uploading RY/CNOT ansatz and one measured Z expectation;
- exact dense statevector simulation capped at 12 qubits;
- supervised trajectory regression, not yet a full physics-informed joint loss over data, candidate ODE residuals and boundary/initial conditions;
- fixed trajectory count/length contract rather than a general ragged-trajectory data contract;
- no prior independent multi-system result against a classical trajectory-function model.

The new DQC-QED-001 benchmark adds a random-Fourier-feature trajectory control with analytic derivatives and the same symbolic distillation/refit path. This tests whether the circuit function model contributes beyond simply fitting a smooth trajectory and differentiating it.

### P1 — Sparse HUBO screening is liable to miss conditional nonlinear terms

The current HUBO builder screens candidate terms primarily by singleton objective quality, then fits pair and cubic interactions among selected terms. This can miss terms whose marginal effect is weak because they are correlated with a dominant linear term (e.g. x³ when x is also present). QED-002's 0/6 Duffing result is consistent with that failure mode.

V2 adds one-for-one support exchange and reserves a shortlist slot for a QAOA-exclusive sample. This is a useful local-search improvement, but its post-hoc diagnostic on QED-002's already inspected systems is not confirmatory. The next fresh benchmark should test a conditional-residual interaction screen against V1/V2 and classical search before replacing anything.

### P1 — Resource accounting needs a common compute ledger

The support-fit budget is useful but incomplete. A mature comparison should report at least:
- support objective evaluations;
- circuit/statevector evaluations and circuit resources;
- optimizer steps and classical floating-point operations or a reproducible work proxy;
- wall time, CPU time, memory and hardware;
- model-training and distillation time separately;
- any quantum-device shots, queue time, calibration and error mitigation if hardware is used.

A fixed number of objective fits alone must never be described as equal compute.

## Complexity-theory boundary

The established inclusion is P ⊆ BQP; whether it is strict is open. If the ambition is quantum advantage over classical polynomial time, the relevant separation target is P != BQP (or carefully specified BPP != BQP), not P = BQP. An equality proof would mean quantum polynomial time offers no additional decision-language power over deterministic polynomial time. This software project cannot promise to resolve that open problem.

Practical engineering targets are narrower:
- implement correct uniform quantum algorithms for well-specified problems;
- identify a theorem-backed or empirically defensible advantage domain;
- compare full end-to-end complexity including data loading, oracle access, precision and readout;
- verify outputs independently with classical certificates where possible;
- distinguish complexity-class claims from hardware performance and finite-size heuristics.

## Next technical priorities

1. Complete DQC-QED-001 and inspect its raw per-run artifacts.
2. Compare DQC trajectory learning with the classical Fourier trajectory control and the best direct symbolic baselines under a fresh seed/initial-condition family.
3. Investigate conditional-residual term screening and one-for-one exchange as a distinct QED V3 proposer; test on a new frozen system family.
4. Add a physics-informed DQC objective combining data fit, ODE residual, initial/boundary conditions and regularisation, while keeping the final law referee independent.
5. Add an out-of-grammar track where the hidden mechanism is not represented in the proposal grammar; require genuinely compositional operator growth, not just support selection.
6. Only after a simulator-based circuit proposal shows a repeatable advantage in a meaningful resource metric should hardware execution be attempted.
7. For every claim, preserve the experiment protocol, code hash, raw artifact, exact seeds, and failed/negative runs.

## Evidence references

- docs/QED_QUANTUM_EQUATION_DISCOVERY.md
- docs/RESULT-QED-002-MMLM-MULTISYSTEM-001.md
- apedp_mmlm/differentiable_qed.py
- tests/test_differentiable_qed.py
- apedp_dyn/qed/referee.py
- apedp_mmlm/quantum_discovery.py
