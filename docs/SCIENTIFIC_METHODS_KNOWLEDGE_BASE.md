# Scientific Methods and Discovery Knowledge Base

**Status:** curated research registry; not a claim of scientific superiority or complete literature coverage.  
**Registry:** [`research/scientific_methods_registry.json`](../research/scientific_methods_registry.json)  
**Validator:** `python -m apedp_dyn.research.registry`

## Purpose

This registry turns the selected research collection into traceable engineering input. It records what a source contributes, which assumptions bound that contribution, what can fail, which capability or benchmark it informs, and whether the repository contains an implementation, a partial conceptual adaptation, a challenge fixture, a benchmark reference, or no mapped code.

The cohort contains **33 selected sources and scientific case studies**, not 33 peer-reviewed papers. It deliberately mixes journal and conference papers, preprints, technical white papers, books, historical documents and company-reported research. These evidence types are never collapsed into one credibility label.

## The five research verdicts

| Verdict | Meaning |
|---|---|
| Adopt | Incorporate the underlying method, subject to a measured implementation and independent validation. |
| Adapt | Borrow a principle without copying a specialist model or overgeneralising its scope. |
| Benchmark | Use primarily as a challenge case or measurement target. |
| Historical | Extract historical lessons only. |
| Hold | Do not treat as a proven result or pass/fail benchmark until unresolved questions are addressed. |

These verdicts are not implementation states. A source can be marked **Adopt** while its implementation status remains `not_mapped`.

Citation provenance has separate states: a verified primary source, a verified bibliographic catalogue (not a claim that the catalogue is the primary text), a verified historical-archive locator (not a claim that the archive page is an authenticated original scan), a pinned URL not reopened in this pass, an unpinned citation, or a user-supplied reference. Turing's paper is recorded as journal-published in 1937 with its 1936 receipt/read dates preserved; *Let's Verify Step by Step* is recorded as an ICLR 2024 paper with a 2023 preprint date.

## Ten reusable capabilities

1. **Structured mathematical search** — representations, invariants, symmetry and proof obligations.
2. **Evolutionary code and algorithm discovery** — populations, lineage, bounded mutations and external evaluators.
3. **Cross-disciplinary hypothesis generation** — competing explanations and transfer between scientific domains.
4. **Formal and intermediate-step verification** — independently check derivations and transformations.
5. **Mechanism-level interpretability** — diagnose neural proposer behaviour through model internals and interventions.
6. **Uncertainty and information-driven search** — quantify uncertainty and measure the value of a new observation.
7. **Adaptive control and online learning** — use feedback under explicit safety and stability constraints.
8. **Active learning and expensive scientific evaluation** — stage cheap screening and costly validation.
9. **Physical and experimental validation** — executable protocols, instruments, measurements and replication.
10. **Hypothesis separation and counterexample discovery** — actively distinguish rivals and seek falsifying cases.

The registry assigns each source to one or more of these capability IDs. The mapping is a proposed transfer relation, not evidence that the source demonstrated the entire capability in other domains.

## Eight benchmark families

| Family | What must be demonstrated |
|---|---|
| Mathematical discovery | Unseen valid constructions or proofs independently checked. |
| Algorithm discovery | Exact correctness and measured performance gains under matched compute. |
| Scientific reasoning | Better hypotheses, step checks, calibration and lower false-claim rates. |
| Dynamical-system modelling | Time-respecting forecast accuracy and calibrated uncertainty under shift. |
| Materials and molecular discovery | Candidate predictions confirmed by higher-fidelity computation or experiments. |
| Quantum computing | Circuit optimisation, decoding and physical control measured separately. |
| Experimental science | Preregistered and independently replicated experimental effects. |
| Engineering optimisation | Functional completeness, equivalence and realistic physical constraints. |

A system must not receive discovery credit for rediscovering a solution exposed during training. Benchmark protocols therefore need publication-date cutoffs, frozen datasets, unseen variants, blind evaluators and independent verification.

## Repository traceability

The following repository evidence existed before this registry was added:

| Existing artifact | What it actually provides | What it does not prove |
|---|---|---|
| `apedp_dyn/sandbox/deepmind_challenge_suite.py` and `tests/test_dyn_deepmind_challenge.py` | Twelve representative claim/evidence challenge fixtures involving AlphaTensor, FunSearch, GraphCast, AlphaFold 3, AlphaDev and Co-Scientist-style cases. | It does not reproduce those proprietary or published discovery systems. |
| `apedp_dyn/proposers/agentic_variation.py` | An experimental agentic variation proposer, drawing on FunSearch/AlphaEvolve and the Agentic Variation Operators idea. It is explicitly not yet measured as better than search alone. | It is not an AlphaEvolve reproduction and has no demonstrated discovery advantage at equal total compute. |
| `apedp_dyn/experiments/discriminating_design.py` | Gaussian expected-information-gain proposal selection and Bayesian updating. | It does not establish that the proposed experiment is physically feasible or that any hypothesis is true. |
| `apedp_dyn/experiments/categorical_design.py`, `categorical_batch_design.py` | Exact finite categorical information-gain ranking and joint batch design under the stated conditional-independence model. | It does not model correlated measurements unless that dependence is represented in the likelihood model. |
| `apedp_dyn/experiments/sequential_session.py` | Closed-loop proposal/update session that updates only after an actual observation is supplied. | It is not a physical laboratory or QEC controller. |
| `apedp_dyn/ode/active_design_eig.py` | Adapter from ODE hypotheses to information-gain experiment selection. | It is not an end-to-end laboratory discovery result. |
| `apedp/ingestion/ingestion_academic_apis.py` | Implemented Crossref metadata lookup with provenance. | Other listed institutional endpoints are configuration only; Crossref absence is not novelty evidence or complete literature coverage. |
| `docs/BENCHMARK_BREAKING_LITERATURE.md` | Audit-only QEC benchmark literature analysis priced against measured resource trade-offs. | The document explicitly states the surveyed candidate constructions have not been built. |

The full file-level mapping for each of the 33 sources is stored in the machine-readable registry. Each record states the mapping scope. This is intentionally conservative: challenge fixtures and conceptual analogies are not labelled as replications.

## Supplemental research already in the repository

The registry links six earlier repository artifacts rather than silently treating them as fully normalized bibliographic records:

- `docs/IDEAS_FROM_OUTSIDE_2026-11-25.md` — paper- and talk-derived proposals with pass criteria. Its proposals are not automatically in force.
- `docs/COMPETITIVE_RESEARCH_2026-11.md` — competitive literature review; its external scores are expressly not re-measured here and may not be comparable.
- `docs/BENCHMARK_BREAKING_LITERATURE.md` — quantum-domain benchmark audit.
- `docs/apedp_x_scientific_evaluation_whitepaper.md` — internal architecture/evaluation synthesis, not an independent external review.
- `apedp/ingestion/ingestion_academic_apis.py` — Crossref-only implemented metadata retrieval.
- `apedp_dyn/sandbox/deepmind_challenge_suite.py` — challenge fixtures, not model replications.

An explicit queue records additional source mentions found in the earlier reviews (including Darwin Gödel Machine, MAP-Elites, Hyperband, ShinkaEvolve, EGG-SR, AI Feynman, POPPER, ALMA, HyperAgents, LLM-SRBench, SR-Scientist, InsightSR, Kosmos, ReplicatorBench and ALDER). They are **not counted as part of the 33-source cohort** and remain marked pending normalization. This prevents a partial bibliography from being presented as complete.

## Important citation and interpretation corrections

- The selected Shannon source is *Communication Theory of Secrecy Systems* (1949), a specific secrecy-systems paper. It should not be misrepresented as the sole source for general information theory; register *A Mathematical Theory of Communication* (1948) separately as a direct companion reference in the next bibliography pass.
- AlphaQubit is a Nature paper published on **20 November 2024**, not 2025.
- Co-Scientist was published in Nature on **19 May 2026**.
- The RL-QEC control paper was published in Nature on **8 July 2026**; the paper says its custom code is proprietary.
- AlphaTensor-Quantum is registered as an arXiv preprint, not assigned the same publication status as the AlphaTensor Nature paper.
- The Standard Model lattice proposal and the distant-planet signals remain **Hold** items in this registry. Candidate status is not a confirmed physical discovery.
- The Molecule.one/OpenAI chemistry source is registered as a joint research preprint/report. Its 10,080-reaction count and yield comparison are source-reported results, not a result independently reproduced by this repository.

## Validation and change control

The validator checks:

- unique source, capability, benchmark and review IDs;
- exactly the five supported verdicts;
- valid cross-references between sources, capabilities and benchmark families;
- explicit source type, publication status, assumptions, limitations and citation state;
- repository-relative paths that exist in the checkout (with path traversal rejected);
- that the declared 33-source cohort size matches the actual records.

Run:

```bash
python -m apedp_dyn.research.registry
pytest -q tests/test_scientific_methods_registry.py
```

Adding a source requires a primary bibliographic pointer or an explicit `url_not_pinned` / `user_supplied_reference_only` status. Changing an implementation state requires an exact repository path and test/benchmark evidence. A paper mention, citation, or challenge fixture alone can never set a source to reproduced.

## Programmatic access

The registry can be loaded and queried without network access:

```python
from apedp_dyn.research import (
    load_registry,
    sources_for_capability,
    sources_for_benchmark,
    sources_by_mapping_status,
)

kb = load_registry()
search_methods = sources_for_capability(kb, "CAP-01")
math_challenges = sources_for_benchmark(kb, "BM-01")
unmapped_sources = sources_by_mapping_status(kb, "not_mapped")
```

The query helpers use stable IDs and fail explicitly on unknown IDs or mapping states. The validator checks source-to-capability links and source-to-benchmark links as well as each benchmark's reverse references to source IDs.

## What remains open

This registry does not yet atomize every paper mentioned by the November research reviews. It also does not contain full-text extraction for every one of the 33 works, reproduce their original experiments, or establish that any synthesis here is better than competing systems. The next steps are to normalize the queued references, implement only the highest-value transferable mechanisms, then run matched, preregistered benchmarks with independent evaluators. A failed transfer is recorded and dropped rather than justified after the fact.
