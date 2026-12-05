# RESULT-QED-002-MMLM-MULTISYSTEM-001

**Status:** benchmark evaluation completed; workflow marked failed only in its final console-summary step  
**Protocol:** docs/PREREG-QED-002-MMLM-MULTISYSTEM.md  
**Protocol version:** 1.1  
**Evaluated revision:** b87f8f119d5d77dcdc305f5fe49b1a16519e3516  
**Workflow:** https://github.com/psalmprax/science/actions/runs/47563790558  
**Raw artifact:** https://github.com/psalmprax/science/actions/runs/47563790558/artifacts/15951535786

## 1. Execution integrity

The benchmark completed all requested system/arm evaluations and wrote the raw
JSON artifact. The dedicated workflow was marked failure after the benchmark
because its reporting code looked for mmlm_wins / mmlm_losses; the corrected
statistical routine had changed these keys to mmlm_system_wins /
mmlm_system_losses. This is a post-measurement CLI reporting defect, not a
benchmark computation failure. A regression test and corrected print labels
are added after this run; the raw artifact is retained unchanged.

Focused tests before the benchmark: **66 passed** in 7.26 seconds.
The development-only exhaustive identifiability gate passed for **18/18**
systems. The benchmark contains six equation families, three coefficient
settings per family, two search seeds, and 36 paired task/seed evaluations
per proposer.

## 2. Primary outcome

A primary success requires both VALID status and exact recovery of the
planted symbolic support under the APEDP referee. A candidate with accurate
forward prediction but a different support is ALTERNATIVE, not a discovery.

| Proposer | Primary successes | Exact-support recoveries | Full five-check certificates | Alternatives | Invalid / abstain |
|---|---:|---:|---:|---:|---:|
| Random restart | 25/36 | 25/36 | 20/36 | 11 | 0 / 0 |
| Boolean GP | 25/36 | 25/36 | 20/36 | 11 | 0 / 0 |
| Genetic algorithm | 22/36 | 22/36 | 18/36 | 14 | 0 / 0 |
| MMLM sparse-HUBO/Koopman-QAOA | **10/36** | **10/36** | **9/36** | **26** | **0 / 0** |
| Simulated annealing | 2/36 | 2/36 | 2/36 | 34 | 0 / 0 |
| Dense QAOA surrogate | 0/36 | 0/36 | 0/36 | 36 | 0 / 0 |
| RIME relaxed | 0/36 | 0/36 | 0/36 | 36 | 0 / 0 |

No MMLM success was unique at the generated-system level: **0 systems** had an
MMLM success while every classical proposer failed. MMLM's 26 alternative
candidates generally predicted the held-out trajectory well, but did not recover
the planted structure. This illustrates why predictive fit and symbolic
identification must remain separate criteria.

## 3. Paired system-level comparisons

Search seeds were averaged within each generated system before the paired
analysis. This avoids treating repeat searches on the same system as independent
problem instances. Exact one-sided sign-test p-values and Holm correction over
the six baseline comparisons were:

| Baseline | MMLM system wins | MMLM system losses | Ties | Exact p | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|
| Random restart | 0 | 12 | 6 | 1.0000 | 1.0000 |
| Boolean GP | 0 | 13 | 5 | 1.0000 | 1.0000 |
| Genetic algorithm | 1 | 10 | 7 | 0.9995 | 1.0000 |
| Simulated annealing | 8 | 1 | 9 | 0.0195 | 0.0781 |
| Dense QAOA surrogate | 9 | 0 | 9 | 0.0020 | 0.0117 |
| RIME relaxed | 9 | 0 | 9 | 0.0020 | 0.0117 |

MMLM is materially better than the two weak baselines in this experiment, but
it is not superior to the leading classical search methods. The nominal
simulated-annealing p-value does not survive the six-way Holm correction.

## 4. Family-level MMLM outcome

| Family | Primary successes / 6 |
|---|---:|
| Harmonic | 2/6 |
| Duffing | 0/6 |
| Pendulum-like | 3/6 |
| Cubic drag | 1/6 |
| Cross damping | 3/6 |
| Biased oscillator | 1/6 |

The most visible failure is Duffing: despite every planted term being present
in the fixed library and the exhaustive development oracle selecting the true
support, MMLM did not recover a single Duffing case. This is a direct search
failure on a supported cubic mechanism, not evidence that the benchmark's
grammar excluded the answer.

## 5. Resource accounting

| Proposer | Mean objective fits | Mean wall seconds |
|---|---:|---:|
| Random restart | 64.00 | 0.00475 |
| Boolean GP | 63.97 | 0.02715 |
| Genetic algorithm | 64.00 | 0.00663 |
| MMLM sparse-HUBO/Koopman-QAOA | 56.94 | 0.03068 |
| Simulated annealing | 59.31 | 0.00477 |
| Dense QAOA surrogate | 64.00 | 0.11084 |
| RIME relaxed | 64.00 | 0.00748 |

The 64-fit limit equalises distinct objective evaluations, not all computation.
MMLM used an average 56.94 objective fits and about 30.7 ms per run. It was
slower than random restart, genetic search, simulated annealing and RIME on the
recorded runner, and only marginally slower than Boolean GP. It therefore
shows no measured total-compute advantage here. The QAOA statevector is
classically simulated; no quantum hardware or quantum speedup is measured.

## 6. Interpretation and decision

**QED-002 is a negative result for the current MMLM sparse-HUBO/Koopman-QAOA
search configuration.** It does not justify replacing the default classical
search, claiming superior equation discovery, or advertising quantum
advantage. It does show that the sparse-HUBO successor outperforms the earlier
dense-QAOA and RIME variants on these systems, while failing to match
random-restart and Boolean GP.

The failure diagnosis points to a search-policy problem, not simply a missing
operator library:

- The problem's fixed grammar contains the true support for all 18 eligible
  systems.
- Classical random-restart and Boolean GP recover the true support in 25/36
  blocks each under the same fit cap.
- MMLM's selected supports frequently have low held-out error but contain
  redundant or substituted nonlinear terms.
- Duffing recovery is 0/6, which is an important target for any revised
  interaction-screening or local-refinement strategy.
- No MMLM-only successful system was found.

The next version must be treated as a new proposer configuration and tested
under a separately frozen protocol. In particular, it should measure whether
QAOA samples contribute candidates that the surrogate ranking and classical
local search would not otherwise offer. The candidate-source attribution
instrumentation is now in the codebase to make that question measurable.

## 7. Scope limits

This benchmark covers six synthetic dimensionless two-state ODE families in a
fixed ten-term library. It is not out-of-grammar discovery, real experimental
physics, cross-domain scientific discovery, general LLM reasoning, comparison
with Claude/frontier models, quantum-hardware execution, or a quantum-advantage
test. QED-001's earlier negative dense-QAOA result remains a separate record.
