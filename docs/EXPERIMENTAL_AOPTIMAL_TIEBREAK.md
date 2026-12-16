# Experimental A-optimal tie-break for exact additive rank plans

This opt-in model leaves all existing planning and verification defaults
unchanged. It does not enter the referee, promotion, preregistration or
holdout path. It applies only to freely combinable exact linear rows with
stated additive costs. For full rank, homoscedastic independent unit noise
and the given parameter coordinates, the covariance of the ordinary
least-squares error is `(XᵀX)⁻¹`: the error is the linear map
`(XᵀX)⁻¹ Xᵀ ε`, so its covariance and expected squared Euclidean norm
follow immediately. Different noise assumptions, parameter units,
correlations and nonlinear behavior can change the preferred design.

The primary verified objective is unchanged: maximize affordable exact
rank, minimize cost, and use an independent extension with
`columns - original_rank` rows. The new API compares only full-rank
members of that optimal cost and count, choosing the one with least exact
trace and then the lexicographically earliest indices. A combination cap
is checked before secondary search: at most 4,096 subsets, through eight
parameters. Singular/unaffordable full-rank requests do not receive a
finite variance result. No claims are made about CNF, prerequisite,
scheduling, heterogeneous measurement error, or arbitrary costs.

The producer computes diagonal cofactors divided by the Gram determinant.
The verifier first replays the separate primary rank-and-cost certificate,
then independently reconstructs outer products and uses augmented
Gauss-Jordan for every eligible secondary objective. It rejects forged
values, inferior plans and exhausted searches; the verifier still passed
with the producer's cofactor routine deliberately disabled.

## Constructed equal-budget controls

Three equal-cost measurements, original zero design, independent
artificial unit noise. There is no physical or held-out experimental
data here.

| Sensitivity model | Existing rank-optimal choice, total expected squared error | Exact A-opt tie-break |
| --- | ---: | ---: |
| Quadratic rows (1,x,x²), central inputs first | 6,177 | 3 |
| Linearized decay-plus-offset, q=3/4, t=0…10 | 1,883 | 600106477573/92802190446 ≈ 6.4665 |
| Same quadratic rows, balanced inputs first | 3 | 3 |

The agent's independent enumeration of all 232 budget-feasible subsets
per case agreed with the respective stated objectives, and exact
Cramer's-rule reconstruction across all eight independent ±1 noise
vectors reproduced the trace. In this example max-volume greedy/exact
D-optimal was 3 for the quadratic and about 6.7874 for the decay case.
Thus the large changes vs an index tie-break illustrate why rank alone
does not determine measurement quality; they do not prove superiority
over known optimal-design methods or over actual experiments.

Reproduce the two tests with
`pytest tests/test_identifiability_geometry.py -k aoptimal`.
