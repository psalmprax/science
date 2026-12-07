# MOSAIC-X Coordinate-Lift Proposer v0.1

**Status:** experimental, proposer-only, not in the default route.

## Problem it addresses

The current value-once search builds univariate pieces from supplied input columns and then composes them. The target-view search explores transformations of the response, but neither directly constructs a data-adaptive coordinate from multiple observed inputs before applying nonlinear functions.

This leaves a gap for mechanisms that are simple in a transformed coordinate, such as:

- difference mechanisms depending on (x_i-x_j);
- interaction mechanisms depending on (x_i x_j);
- nonlinear responses to an affine combination of two variables;
- a nonlinear coordinate combined with one or two context variables.

This is a repository-specific gap hypothesis, not a claim that coordinate transformations are new in the literature.

## Proposed method

1. Robustly centre and scale each observed input using its median and interquartile range (falling back to standard deviation when needed).
2. Enumerate pairwise affine coordinates over a fixed half-circle of directions:
   (z_{ij,	heta}=cos(	heta)(x_i-m_i)/s_i+sin(	heta)(x_j-m_j)/s_j).
3. Also construct a centred/scaled pairwise-product coordinate for each input pair.
4. Rank affine and product coordinates with a cheap, winsorised, quantile-binned profile score across several response views. The score is a search-priority heuristic only; it is not a significance test, a model-selection statistic or an acceptance rule.
5. Add (z), (z^2), and up to two high-scoring original context variables to a temporary augmented table.
6. Run the existing value-once / target-view proposer on that temporary representation.
7. Substitute the discovered coordinate back into the original variables and evaluate the mapped expression on the original input rows. The existing view search has already fitted the candidate against the original response on those same rows expressed in lifted coordinates; the mapped form preserves that data-derived coordinate rather than refitting its scale and direction a second time.
8. Leave all adjudication, confirmation, holdout and promotion decisions to the existing APEDP referee.

## Why this is different from the existing S5/S8 path

- S5 searches one-input pieces and composes them.
- S8 changes views of the target and searches over existing input leaves.
- This proposer creates new, data-scaled, multivariate input coordinates *before* applying the existing nonlinear search vocabulary.

It is deliberately modest in v0.1: pairwise affine and multiplicative coordinates plus square lifts, rather than unrestricted symbolic coordinate invention. This keeps the search bounded and makes the contribution measurable.

## Safety and integration boundary

- Status remains `experimental`.
- Nothing in the production/default route calls this proposer.
- It does not import or modify the referee.
- It cannot accept, promote or certify its own candidates.
- It does not change the production grammar, discovery thresholds, canonical specification, holdout policy or governance pins.
- The default vocabulary is the current in-force value-once vocabulary. Extended operators require an explicit experimental ablation; they are not enabled by this proposer by default.
- All candidate expressions are mapped back to the original input names and checked on the original training data. Constant fitting occurs inside the existing search on the original response and lifted input columns; coordinate weights and centring are not re-optimised after mapping.

## Known limitations

- Pairwise affine and product coordinates may miss three-way or more complex nonlinear latent coordinates.
- A profile score can favour spurious correlations; it only prioritises search and must not be used as evidence.
- The angular grid can miss an optimal direction.
- The proposer can return longer approximations and can increase the candidate pool; the existing referee still must reject unsupported explanations.
- It may add computational cost without increasing the number of correct candidates.
- Correlated measurement noise, outliers and insufficient excitation can make the coordinate ranking misleading.
- It does not yet include search-space cartography, operator discovery, or an adaptive meta-search controller.



## Compute budget and diagnostic reporting

The proposer accepts `max_seconds` (default: 15 process-CPU seconds). The budget is propagated through coordinate scoring, value-once generation/refinement and target-view search. It is cooperative: checks occur between generation units and inside least-squares residual callbacks, but one already-running NumPy/SciPy kernel cannot be preempted. The proposer reports `budget_seconds`, measured `cpu_seconds`, `budget_exhausted`, coordinate attempts and per-coordinate search summaries in `last_run`. The process-CPU clock excludes time spent blocked or descheduled; a single active numeric kernel can overrun the budget. This is a soft compute budget, not a hard wall-clock or resource-isolation guarantee. Exhausting the budget is an abstention/partial-proposal condition, not evidence that the hypothesis class is exhausted.

A small real-search integration test exercises the proposer through the actual value-once and target-view implementation, in addition to the mapping unit test that uses a controlled stub. A zero-budget test ensures the inner search is not entered.

## Required evaluation before any adoption

A future preregistered evaluation must be reviewed by a separate reviewer before freezing and before results, following `AGENTS.md` §1.6. It must compare:

- the current search alone;
- the current search plus S5/S8 where relevant;
- coordinate-lift alone as a proposer;
- current search plus coordinate-lift candidates.

All arms must use the same training data, CPU budget and downstream referee. The test families must include difference, interaction, chirp, knee, twin-rate and other structures, with at least one independently authored blind family not used to design the proposer. Results must report candidate recall separately from final adjudicated reports, including true-law, accurate-non-law and wrong buckets, along with cost and confidence bounds.

No performance result is claimed by this document. The proposer is a research prototype awaiting controlled evaluation.
