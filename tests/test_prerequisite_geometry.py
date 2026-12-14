"""Adversarial and reference checks for prerequisite-aware design."""
from dataclasses import replace
from fractions import Fraction
from random import Random

import pytest

from apedp_dyn.discovery_l2.identifiability_geometry import RankSearchLimitError
from apedp_dyn.discovery_l2.prerequisite_geometry import (
    plan_prerequisite_rank_extension,
    verify_prerequisite_rank_extension,
)


def problem(n, prerequisites=(), **overrides):
    options = dict(
        prerequisites=list(prerequisites), setup_groups=[()] * n,
        setup_costs=[], conflicts=[], capacities=[], usage=[[] for _ in range(n)],
    )
    options.update(overrides)
    return options


def check(design, candidates, costs, options):
    plan = plan_prerequisite_rank_extension(design, candidates, costs, **options)
    assert verify_prerequisite_rank_extension(design, candidates, costs, plan, **options)
    return plan


def test_dependent_prerequisite_is_not_discarded():
    design, candidates, costs = [[1, 0]], [[0, 1], [1, 0]], [2, 3]
    options = problem(2, [(0, 1)])
    plan = check(design, candidates, costs, options)
    assert (plan.selected, plan.planned_rank, plan.stated_cost) == ((0, 1), 2, 5)
    assert not verify_prerequisite_rank_extension(
        design, candidates, costs, replace(plan, selected=(0,), stated_cost=2), **options,
    )


def test_transitive_reverse_order_zero_prerequisites_and_shared_setup():
    design = [[0, 0]]
    candidates = [[1, 0], [0, 1], [0, 0], [0, 0]]
    options = problem(
        4, [(0, 2), (2, 3), (1, 3)], setup_groups=[(0,)] * 4, setup_costs=[5],
    )
    plan = check(design, candidates, [1, 1, 1, 1], options)
    assert (plan.selected, plan.planned_rank, plan.stated_cost) == ((0, 1, 2, 3), 2, 9)


@pytest.mark.parametrize("extra", [
    {"conflicts": [(0, 1)]},
    {"capacities": [1], "usage": [[1], [1]]},
    {"budget": 1},
])
def test_prerequisite_constraints_and_budget(extra):
    options = problem(2, [(0, 1)], **extra)
    plan = check([[0]], [[1], [0]], [1, 1], options)
    assert plan.selected == ()
    assert plan.planned_rank == 0
    assert plan.achievable_rank == int("budget" in extra)


@pytest.mark.parametrize("edges", [
    [(0, 0)], [(0, 1), (1, 0)], [(0, 1), (0, 1)], [(0, 2)], [(True, 1)],
])
def test_invalid_edges_fail_closed(edges):
    design, candidates, costs = [[0]], [[1], [0]], [1, 1]
    plan = plan_prerequisite_rank_extension(design, candidates, costs, **problem(2))
    options = problem(2, edges)
    with pytest.raises(ValueError):
        plan_prerequisite_rank_extension(design, candidates, costs, **options)
    assert not verify_prerequisite_rank_extension(design, candidates, costs, plan, **options)


def test_tampering_and_search_exhaustion():
    design, candidates, costs = [[0, 0]], [[1, 0], [0, 1]], [1, 1]
    options = problem(2)
    plan = check(design, candidates, costs, options)
    for forged in (replace(plan, stated_cost=0), replace(plan, achievable_rank=1),
                   replace(plan, selected=(0, 0)), replace(plan, selected=(1, 0))):
        assert not verify_prerequisite_rank_extension(design, candidates, costs, forged, **options)
    with pytest.raises(RankSearchLimitError):
        plan_prerequisite_rank_extension(design, candidates, costs, **options, node_limit=1)
    with pytest.raises(RankSearchLimitError):
        verify_prerequisite_rank_extension(design, candidates, costs, plan, **options, node_limit=3)


@pytest.mark.parametrize("seed", range(40))
def test_independent_exhaustive_reference(seed):
    rng = Random(seed)
    n = 7
    order = list(range(n))
    rng.shuffle(order)
    edges = [(order[i], order[j]) for i in range(n) for j in range(i)
             if rng.random() < 0.22]
    candidates = [[Fraction(rng.randrange(-2, 3), rng.randrange(1, 4))
                   for _ in range(3)] for _ in range(n)]
    options = problem(
        n, edges, setup_groups=[(rng.randrange(2),) for _ in range(n)],
        setup_costs=[2, 3], capacities=[4, 5],
        usage=[[rng.randrange(3), rng.randrange(3)] for _ in range(n)],
        conflicts=[(i, j) for i in range(n) for j in range(i) if rng.random() < 0.12],
        budget=rng.randrange(12),
    )
    check([[1, 0, 0]], candidates, [rng.randrange(5) for _ in range(n)], options)
