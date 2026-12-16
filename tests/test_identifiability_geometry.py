from dataclasses import replace
from fractions import Fraction
from random import Random

import pytest

from apedp_dyn.discovery_l2.identifiability_geometry import (
    MAX_WITNESS_BITS,
    RankConstraintInfeasibleError,
    RankSearchLimitError,
    analyze_linear_identifiability,
    plan_constrained_rank_extension,
    plan_logic_rank_extension,
    plan_prerequisite_rank_extension,
    plan_rank_extension,
    plan_resource_rank_extension,
    verify_constrained_rank_extension,
    verify_linear_identifiability,
    verify_logic_rank_extension,
    verify_prerequisite_rank_extension,
    verify_rank_extension,
    verify_resource_rank_extension,
)


def check_kernel(design, result):
    assert verify_linear_identifiability(design, result)
    free = [j for j in range(result.columns) if j not in result.pivots]
    assert len(result.nullspace) == len(free) == result.nullity
    for k, vector in enumerate(result.nullspace):
        assert all(sum(a * b for a, b in zip(row, vector, strict=True)) == 0 for row in design)
        assert [vector[j] for j in free] == [int(k == i) for i in range(len(free))]


def test_individual_parameters_confounded_but_sum_identified():
    design = [[1, 1, 0], [2, 2, 0], [0, 0, 1]]
    result = analyze_linear_identifiability(design)
    assert result.rank == 2
    assert result.nullspace == ((Fraction(-1), Fraction(1), Fraction(0)),)
    assert result.identifiable_coordinates == (False, False, True)
    assert result.identifies_functional([1, 1, 0])
    assert not result.identifies_functional([1, -1, 0])
    check_kernel(design, result)


@pytest.mark.parametrize("design, rank", [
    ([[0, 0], [0, 0]], 0), ([[0, 1]], 1), ([[1], [2], [3]], 1),
    ([[1, 2], [2, 4], [3, 6]], 1), ([[1, 0], [0, 1]], 2),
    ([[2**30, 2**30 - 1], [2**30 - 1, 2**30 - 2]], 2),
    ([[1, 2, 3, 4]], 1), ([[0, 0, 2], [0, 1, 0]], 2),
])
def test_exact_rank_and_witness(design, rank):
    result = analyze_linear_identifiability(design)
    assert result.rank == rank
    check_kernel(design, result)


@pytest.mark.parametrize("design", [[], [[]], [[1], [1, 2]], [[True]], [[1.0]],
                                     [[2**32]], [[0] * 17], [[0]] * 33, [(1,)]])
def test_invalid_or_unbounded_design(design):
    with pytest.raises(ValueError):
        analyze_linear_identifiability(design)


def test_functional_validation():
    result = analyze_linear_identifiability([[1, 2]])
    for coefficients in ([1], [True, 1], [2**32, 1], [1.0, 2]):
        with pytest.raises(ValueError):
            result.identifies_functional(coefficients)


@pytest.mark.parametrize("rank", range(1, 9))
def test_constructed_rank_and_row_operation_invariance(rank):
    # Independent known-rank construction: the first rank columns are I.
    rng = Random(107 + rank)
    design = [[int(i == j) for j in range(rank)] + [rng.randrange(-9, 10) for _ in range(3)]
              for i in range(rank)]
    transformed = [[3 * v for v in row] for row in reversed(design)]
    transformed.append([sum(row[j] for row in design) for j in range(rank + 3)])
    original = analyze_linear_identifiability(design)
    observed = analyze_linear_identifiability(transformed)
    assert original.rank == observed.rank == rank
    assert original.nullspace == observed.nullspace
    check_kernel(transformed, observed)


def test_exact_rational_design_and_functional():
    design = [[Fraction(1, 3), Fraction(2, 5)], [Fraction(2, 3), Fraction(4, 5)]]
    result = analyze_linear_identifiability(design)
    assert result.rank == 1
    assert result.nullspace == ((Fraction(-6, 5), Fraction(1)),)
    assert result.identifies_functional([Fraction(1, 3), Fraction(2, 5)])
    assert not result.identifies_functional([1, 1])
    check_kernel(design, result)


@pytest.mark.parametrize("value", [Fraction(1, 2**32), Fraction(2**32, 3), complex(1, 0), "1/2"])
def test_invalid_rational_inputs(value):
    with pytest.raises(ValueError):
        analyze_linear_identifiability([[value]])
    assert not verify_linear_identifiability([[value]], analyze_linear_identifiability([[1]]))


@pytest.mark.parametrize("case", ["rank", "columns", "pivot", "row", "kernel", "dependent", "huge", "bool", "missing", "wrong_design"])
def test_reject_forged_rank_certificates(case):
    design = [[1, 2, 0], [2, 4, 0], [0, 0, 1]]
    result = analyze_linear_identifiability(design)
    assert verify_linear_identifiability(design, result)
    if case == "rank":
        result = replace(result, rank=3)
    elif case == "columns":
        result = replace(result, columns=4)
    elif case == "pivot":
        result = replace(result, pivots=(0, 0))
    elif case == "row":
        result = replace(result, pivot_rows=(0, 1))
    elif case == "kernel":
        result = replace(result, nullspace=((Fraction(-3), Fraction(1), Fraction(0)),))
    elif case == "dependent":
        result = replace(result, nullspace=((Fraction(0),) * 3,))
    elif case == "huge":
        result = replace(result, nullspace=((Fraction(1 << MAX_WITNESS_BITS), Fraction(1), Fraction(0)),))
    elif case == "bool":
        result = replace(result, pivot_rows=(False, 2))
    elif case == "missing":
        result = replace(result, nullspace=())
    else:
        design[0][1] = 3
    assert not verify_linear_identifiability(design, result)


def test_rank_witness_with_pivot_swaps():
    design = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    result = analyze_linear_identifiability(design)
    assert result.rank == 3
    assert verify_linear_identifiability(design, result)


def test_cost_optimal_rank_extension_and_unresolved_dimensions():
    design = [[1, 1, 0]]
    candidates = [[2, 2, 0], [1, -1, 0], [0, 0, 1], [3, -3, 0]]
    plan = plan_rank_extension(design, candidates, [1, 5, 3, 2], budget=4)
    assert (plan.original_rank, plan.achievable_rank, plan.planned_rank) == (1, 3, 2)
    assert plan.selected == (3,)
    assert plan.stated_cost == 2 and plan.unresolved_dimensions == 1
    full = plan_rank_extension(design, candidates, [1, 5, 3, 2], budget=5)
    assert full.selected == (3, 2) and full.planned_rank == 3
    assert full.stated_cost == 5 and full.unresolved_dimensions == 0


def test_extension_cannot_claim_unavailable_rank():
    plan = plan_rank_extension([[1, 0, 0]], [[2, 0, 0], [0, 1, 0]], [1, 2])
    assert plan.achievable_rank == plan.planned_rank == 2
    assert plan.selected == (1,) and plan.unresolved_dimensions == 1
    empty = plan_rank_extension([[1, 0]], [], [], budget=0)
    assert empty.achievable_rank == empty.planned_rank == 1 and empty.selected == ()
    identified = plan_rank_extension([[1, 0], [0, 1]], [[1, 1]], [1])
    assert identified.selected == () and identified.unresolved_dimensions == 0


@pytest.mark.parametrize("candidates,costs,budget", [
    ([[1]], [1], None), ([[1, 2]], [], None), ([[1, 2]], [-1], None),
    ([[1, 2]], [True], None), ([[1, 2]], [1], -1), ([[1, 2]], [1], False),
    ([[1, 2]] * 33, [1] * 33, None), ([[1.0, 2]], [1], None),
    ([[1, 2]], [2**32], None),
])
def test_extension_rejects_invalid_inputs(candidates, costs, budget):
    with pytest.raises(ValueError):
        plan_rank_extension([[1, 0]], candidates, costs, budget=budget)


def test_extension_does_not_require_large_combined_design():
    design = [[1, 0]] * 32
    plan = plan_rank_extension(design, [[0, 1]], [1])
    assert plan.planned_rank == 2 and plan.selected == (0,)


def test_rational_extension_and_zero_budget():
    design = [[Fraction(1, 3), Fraction(2, 3)]]
    candidates = [[1, 2], [Fraction(1, 2), 0]]
    zero = plan_rank_extension(design, candidates, [1, 1], budget=0)
    assert zero.planned_rank == 1 and zero.achievable_rank == 2 and zero.selected == ()
    plan = plan_rank_extension(design, candidates, [1, 1], budget=1)
    assert plan.selected == (1,) and plan.planned_rank == 2


def test_zero_cost_measurements_increase_rank_under_zero_budget():
    design = [[1, 0, 0]]
    candidates = [[2, 0, 0], [0, 1, 0], [0, 2, 0], [0, 0, 1]]
    costs = [0, 0, 0, 1]
    plan = plan_rank_extension(design, candidates, costs, budget=0)
    assert plan.selected == (1,)
    assert (plan.planned_rank, plan.achievable_rank, plan.stated_cost) == (2, 3, 0)
    assert verify_rank_extension(design, candidates, costs, plan, budget=0)
    assert verify_rank_extension(design, candidates, costs, replace(plan, selected=(2,)), budget=0)


@pytest.mark.parametrize("case", [
    "rank", "base", "achievable", "cost", "width", "bool", "index", "duplicate",
    "dependent", "expensive", "suboptimal", "overbudget",
])
def test_rank_extension_verifier_rejects_forged_plans(case):
    design = [[1, 0, 0, 0]]
    candidates = [[0, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 3, 0, 0], [0, 0, 0, 1]]
    costs = [1, 1, 2, 3, 9]
    plan = plan_rank_extension(design, candidates, costs, budget=5)
    assert verify_rank_extension(design, candidates, costs, plan, budget=5)
    modifications = {
        "rank": {"planned_rank": 4}, "base": {"original_rank": 0},
        "achievable": {"achievable_rank": 3}, "cost": {"stated_cost": 2},
        "width": {"columns": 5}, "bool": {"selected": (False, 2)},
        "index": {"selected": (0, 9)}, "duplicate": {"selected": (0, 0)},
        "dependent": {"selected": (0, 1), "stated_cost": 2},
        "expensive": {"selected": (3, 2), "stated_cost": 5},
        "suboptimal": {"selected": (0,), "planned_rank": 2, "stated_cost": 1},
        "overbudget": {"selected": (0, 2, 4), "planned_rank": 4, "stated_cost": 12},
    }
    assert not verify_rank_extension(design, candidates, costs, replace(plan, **modifications[case]), budget=5)


def test_verifier_does_not_call_planner_or_producing_rank_solver(monkeypatch):
    from apedp_dyn.discovery_l2 import identifiability_geometry as geometry

    design = [[Fraction(1, 2), Fraction(2, 3)]] * 32
    candidates = [[1, 0]] * 32
    costs = [0] * 32
    plan = plan_rank_extension(design, candidates, costs, budget=0)

    def forbidden(*args, **kwargs):
        pytest.fail("verification must not call the producing solver")

    monkeypatch.setattr(geometry, "plan_rank_extension", forbidden)
    monkeypatch.setattr(geometry, "analyze_linear_identifiability", forbidden)
    assert verify_rank_extension(design, candidates, costs, plan, budget=0)


def test_rank_extension_verifier_rejects_invalid_problem():
    plan = plan_rank_extension([[1, 0]], [[0, 1]], [1])
    assert not verify_rank_extension([[1, 0]], [[0, 1]], [-1], plan)
    assert not verify_rank_extension([[True, 0]], [[0, 1]], [1], plan)
    assert not verify_rank_extension([[1, 0]], [[0, 1]], [1], plan, budget=False)


def test_shared_setup_cost_changes_optimal_choice():
    design = [[1, 0, 0]]
    candidates = [[0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]]
    costs = [1, 1, 3, 3]
    constraints = {"setup_ids": [0, 0, None, None], "setup_costs": [3], "conflicts": []}
    plan = plan_constrained_rank_extension(design, candidates, costs, budget=5, **constraints)
    assert plan.selected == (0, 1) and plan.planned_rank == 3 and plan.stated_cost == 5
    assert verify_constrained_rank_extension(design, candidates, costs, plan, budget=5, **constraints)
    partial = plan_constrained_rank_extension(design, candidates, costs, budget=3, **constraints)
    assert partial.selected == (2,) and partial.planned_rank == 2 and partial.stated_cost == 3


def test_conflicts_can_reduce_achievable_rank():
    design = [[1, 0, 0]]
    candidates = [[0, 1, 0], [0, 0, 1]]
    constraints = {"setup_ids": [None, None], "setup_costs": [], "conflicts": [(0, 1)]}
    plan = plan_constrained_rank_extension(design, candidates, [0, 0], **constraints)
    assert plan.selected == (0,) and plan.achievable_rank == plan.planned_rank == 2
    assert verify_constrained_rank_extension(design, candidates, [0, 0], plan, **constraints)


def test_constrained_optimum_beats_cheapest_first():
    design = [[0, 0]]
    candidates = [[1, 0], [0, 1], [1, 1]]
    constraints = {"setup_ids": [None] * 3, "setup_costs": [], "conflicts": [(0, 1), (0, 2)]}
    plan = plan_constrained_rank_extension(design, candidates, [0, 2, 2], budget=4, **constraints)
    assert plan.selected == (1, 2) and plan.planned_rank == 2 and plan.stated_cost == 4
    assert verify_constrained_rank_extension(design, candidates, [0, 2, 2], plan, budget=4, **constraints)


@pytest.mark.parametrize("setup_ids,setup_costs,conflicts", [
    ([None], [], []), ([False, None], [0], []), ([1, None], [0], []),
    ([0, None], [-1], []), ([0, None], [True], []), ([0, None], [2**32], []),
    ([None, None], [], [(0, 0)]), ([None, None], [], [(0, 2)]),
    ([None, None], [], [(False, 1)]), ([None, None], [], [[0, 1]]),
])
def test_invalid_constraints(setup_ids, setup_costs, conflicts):
    design, candidates, costs = [[1, 0]], [[0, 1], [0, 1]], [1, 1]
    kwargs = {"setup_ids": setup_ids, "setup_costs": setup_costs, "conflicts": conflicts}
    with pytest.raises(ValueError):
        plan_constrained_rank_extension(design, candidates, costs, **kwargs)
    assert not verify_constrained_rank_extension(design, candidates, costs,
                                                 plan_rank_extension(design, candidates, costs), **kwargs)


def test_duplicate_conflicts_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        plan_constrained_rank_extension([[1, 0]], [[0, 1]] * 3, [0] * 3,
                                        setup_ids=[None] * 3, setup_costs=[], conflicts=[(0, 1), (1, 0)])


def test_empty_and_oversized_constrained_pools():
    plan = plan_constrained_rank_extension([[1, 0]], [], [], setup_ids=[], setup_costs=[], conflicts=[])
    assert plan.selected == () and plan.planned_rank == plan.achievable_rank == 1
    assert verify_constrained_rank_extension([[1, 0]], [], [], plan, setup_ids=[], setup_costs=[], conflicts=[])
    with pytest.raises(ValueError, match="too many"):
        plan_constrained_rank_extension([[1, 0]], [[0, 1]] * 11, [0] * 11,
                                        setup_ids=[None] * 11, setup_costs=[], conflicts=[])


@pytest.mark.parametrize("change", [
    {"selected": (0, 1)}, {"selected": (False,)}, {"selected": (1,)},
    {"stated_cost": 1}, {"planned_rank": 3}, {"achievable_rank": 3}, {"columns": 4},
])
def test_constrained_verifier_rejects_forged_plan(change):
    design, candidates, costs = [[1, 0, 0]], [[0, 1, 0], [0, 0, 1]], [0, 0]
    kwargs = {"setup_ids": [None, None], "setup_costs": [], "conflicts": [(0, 1)], "budget": 0}
    plan = plan_constrained_rank_extension(design, candidates, costs, **kwargs)
    assert verify_constrained_rank_extension(design, candidates, costs, plan, **kwargs)
    assert not verify_constrained_rank_extension(design, candidates, costs, replace(plan, **change), **kwargs)


def test_constrained_verifier_independent_of_producer(monkeypatch):
    from apedp_dyn.discovery_l2 import identifiability_geometry as geometry

    design = [[Fraction(1, 3), Fraction(2, 3)]]
    candidates = [[1, 0], [2, 0]]
    kwargs = {"setup_ids": [0, 0], "setup_costs": [0], "conflicts": [], "budget": 0}
    plan = plan_constrained_rank_extension(design, candidates, [0, 0], **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("verification must not call producer")

    monkeypatch.setattr(geometry, "analyze_linear_identifiability", forbidden)
    monkeypatch.setattr(geometry, "plan_constrained_rank_extension", forbidden)
    assert verify_constrained_rank_extension(design, candidates, [0, 0], plan, **kwargs)


def test_multi_setup_and_capacity_rank_plan():
    design = [[0, 0, 0]]
    candidates = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]
    costs = [1, 1, 1, 4]
    kwargs = {"setup_groups": [(0, 1), (1,), (0,), ()], "setup_costs": [2, 1],
                  "conflicts": [], "capacities": [2, 1], "usage": [[1, 1], [1, 0], [1, 0], [1, 1]], "budget": 5}
    plan = plan_resource_rank_extension(design, candidates, costs, **kwargs)
    assert plan.selected == (0, 1)
    assert (plan.achievable_rank, plan.planned_rank, plan.stated_cost) == (2, 2, 5)
    assert verify_resource_rank_extension(design, candidates, costs, plan, **kwargs)
    assert not verify_resource_rank_extension(design, candidates, costs, replace(plan, achievable_rank=3), **kwargs)
    assert not verify_resource_rank_extension(design, candidates, costs, replace(plan, selected=(0, 3)), **kwargs)


def test_resource_setup_charged_once_for_multiple_groups():
    design = [[0, 0]]
    candidates = [[1, 0], [0, 1]]
    kwargs = {"setup_groups": [(0, 1), (0, 1)], "setup_costs": [3, 5], "conflicts": [],
                  "capacities": [], "usage": [[], []], "budget": 8}
    plan = plan_resource_rank_extension(design, candidates, [0, 0], **kwargs)
    assert plan.selected == (0, 1) and plan.stated_cost == 8
    assert verify_resource_rank_extension(design, candidates, [0, 0], plan, **kwargs)
    assert not verify_resource_rank_extension(design, candidates, [0, 0], replace(plan, stated_cost=0), **kwargs)


@pytest.mark.parametrize("change", [
    {"setup_groups": [(0, 0), ()]}, {"setup_groups": [(False,), ()]},
    {"setup_groups": [(1,), ()]}, {"setup_groups": [[0], []]},
    {"setup_costs": [-1]}, {"capacities": [False]}, {"capacities": [-1]},
    {"usage": [[-1], [0]]}, {"usage": [[0], []]}, {"usage": [[True], [0]]},
    {"conflicts": [(0, 0)]}, {"budget": False}, {"node_limit": 0}, {"node_limit": 100001},
])
def test_invalid_resource_problem(change):
    design, candidates, costs = [[0, 0]], [[1, 0], [0, 1]], [0, 0]
    kwargs = {"setup_groups": [(0,), ()], "setup_costs": [1], "conflicts": [], "capacities": [1], "usage": [[1], [1]]}
    plan = plan_resource_rank_extension(design, candidates, costs, **kwargs)
    kwargs.update(change)
    with pytest.raises(ValueError):
        plan_resource_rank_extension(design, candidates, costs, **kwargs)
    assert not verify_resource_rank_extension(design, candidates, costs, plan, **kwargs)


def test_resource_search_exhaustion_never_certifies():
    design, candidates, costs = [[0, 0]], [[1, 0], [0, 1]], [1, 1]
    kwargs = {"setup_groups": [(), ()], "setup_costs": [], "conflicts": [], "capacities": [], "usage": [[], []], "budget": 0}
    plan = plan_resource_rank_extension(design, candidates, costs, **kwargs)
    with pytest.raises(RankSearchLimitError):
        plan_resource_rank_extension(design, candidates, costs, node_limit=1, **kwargs)
    with pytest.raises(RankSearchLimitError):
        verify_resource_rank_extension(design, candidates, costs, plan, node_limit=1, **kwargs)


def test_resource_verifier_without_producing_algorithms(monkeypatch):
    from apedp_dyn.discovery_l2 import identifiability_geometry as geometry

    design, candidates, costs = [[0, 0]], [[1, 0], [0, 1]], [0, 0]
    kwargs = {"setup_groups": [(), ()], "setup_costs": [], "conflicts": [], "capacities": [], "usage": [[], []]}
    plan = plan_resource_rank_extension(design, candidates, costs, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("verification must not call producer")

    monkeypatch.setattr(geometry, "analyze_linear_identifiability", forbidden)
    monkeypatch.setattr(geometry, "plan_resource_rank_extension", forbidden)
    monkeypatch.setattr(geometry, "_extend_projected_basis", forbidden)
    assert verify_resource_rank_extension(design, candidates, costs, plan, **kwargs)


def test_resource_full_size_pruned_search():
    design = [[0] * 16 for _ in range(32)]
    candidates = [[int(i % 16 == j) for j in range(16)] for i in range(32)]
    kwargs = {"setup_groups": [() for _ in candidates], "setup_costs": [], "conflicts": [],
                  "capacities": [16], "usage": [[1] for _ in candidates], "budget": 0, "node_limit": 1024}
    plan = plan_resource_rank_extension(design, candidates, [0] * 32, **kwargs)
    assert plan.selected == tuple(range(16)) and plan.achievable_rank == plan.planned_rank == 16
    assert verify_resource_rank_extension(design, candidates, [0] * 32, plan, **kwargs)


@pytest.mark.parametrize("capacity,expected_rank", [(0, 0), (3, 3), (8, 8), (16, 16)])
def test_resource_tight_capacity_pruning(capacity, expected_rank):
    design = [[0] * 16 for _ in range(32)]
    candidates = [[int(i % 16 == j) for j in range(16)] for i in range(32)]
    kwargs = {"setup_groups": [()] * 32, "setup_costs": [], "conflicts": [],
                  "capacities": [capacity], "usage": [[1]] * 32, "budget": 0, "node_limit": 1024}
    plan = plan_resource_rank_extension(design, candidates, [0] * 32, **kwargs)
    assert plan.selected == tuple(range(expected_rank))
    assert plan.achievable_rank == plan.planned_rank == expected_rank
    assert verify_resource_rank_extension(design, candidates, [0] * 32, plan, **kwargs)


def test_resource_capacity_bound_preserves_free_usage():
    design = [[0, 0, 0]]
    candidates = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    kwargs = {"setup_groups": [()] * 3, "setup_costs": [], "conflicts": [],
                  "capacities": [0, 1], "usage": [[0, 1], [0, 0], [1, 0]], "budget": 0}
    plan = plan_resource_rank_extension(design, candidates, [0] * 3, **kwargs)
    assert plan.selected == (0, 1) and plan.achievable_rank == 2
    assert verify_resource_rank_extension(design, candidates, [0] * 3, plan, **kwargs)


@pytest.mark.parametrize("groups,expected", [(2, (0, 17)), (4, (0, 8, 17, 25)),
                                               (8, (0, 4, 8, 12, 17, 21, 25, 29))])
def test_resource_conflict_clique_pruning(groups, expected):
    from itertools import combinations

    design = [[0] * 16]
    candidates = [[int(i % 16 == j) for j in range(16)] for i in range(32)]
    width = 32 // groups
    conflicts = [pair for g in range(groups)
                 for pair in combinations(range(g * width, (g + 1) * width), 2)]
    kwargs = {"setup_groups": [()] * 32, "setup_costs": [], "conflicts": conflicts,
                  "capacities": [], "usage": [[] for _ in candidates], "budget": 0, "node_limit": 1024}
    plan = plan_resource_rank_extension(design, candidates, [0] * 32, **kwargs)
    assert plan.selected == expected
    assert plan.planned_rank == plan.achievable_rank == groups
    assert verify_resource_rank_extension(design, candidates, [0] * 32, plan, **kwargs)


def test_conflict_cliques_do_not_treat_connected_components_as_exclusive():
    design = [[0, 0, 0]]
    candidates = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    kwargs = {"setup_groups": [()] * 3, "setup_costs": [], "conflicts": [(0, 1), (1, 2)],
                  "capacities": [], "usage": [[], [], []], "budget": 0}
    plan = plan_resource_rank_extension(design, candidates, [0] * 3, **kwargs)
    assert plan.selected == (0, 2) and plan.achievable_rank == 2
    assert verify_resource_rank_extension(design, candidates, [0] * 3, plan, **kwargs)


def test_conflict_bound_certifies_known_optimum_at_root():
    design, candidates, costs = [[0, 0]], [[1, 0], [0, 1]], [0, 0]
    kwargs = {"setup_groups": [(), ()], "setup_costs": [], "conflicts": [(0, 1)], "capacities": [], "usage": [[], []]}
    plan = plan_resource_rank_extension(design, candidates, costs, **kwargs)
    assert plan.selected == (0,) and plan.achievable_rank == 1
    assert verify_resource_rank_extension(design, candidates, costs, plan, node_limit=1, **kwargs)


@pytest.mark.parametrize("bound", ["_capacity_rank_upper", "_conflict_rank_upper", "_can_improve_rank_score"])
def test_resource_verifier_rejects_plan_from_corrupted_producer_bound(monkeypatch, bound):
    from apedp_dyn.discovery_l2 import identifiability_geometry as geometry

    design = [[0, 0]]
    candidates = [[1, 0], [1, 0], [0, 1]]
    costs = [4, 1, 1]
    kwargs = {"setup_groups": [()] * 3, "setup_costs": [], "conflicts": [], "capacities": [2],
                  "usage": [[1]] * 3, "budget": 2}
    expected = plan_resource_rank_extension(design, candidates, costs, **kwargs)
    assert expected.selected == (1, 2) and expected.planned_rank == 2

    def corrupt(*args, **kwargs):
        return False if bound == "_can_improve_rank_score" else args[0]

    monkeypatch.setattr(geometry, bound, corrupt)
    flawed = plan_resource_rank_extension(design, candidates, costs, **kwargs)
    assert flawed != expected
    # Verify both before forbidding every producer helper, to detect common-mode errors.
    assert verify_resource_rank_extension(design, candidates, costs, expected, **kwargs)
    assert not verify_resource_rank_extension(design, candidates, costs, flawed, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("verification called a producer pruning helper")

    for name in ("_capacity_rank_upper", "_conflict_rank_upper", "_can_improve_rank_score"):
        monkeypatch.setattr(geometry, name, forbidden)
    assert verify_resource_rank_extension(design, candidates, costs, expected, **kwargs)
    assert not verify_resource_rank_extension(design, candidates, costs, flawed, **kwargs)


@pytest.mark.parametrize("seed", range(32))
def test_resource_bounds_against_unpruned_two_column_reference(seed):
    from itertools import combinations

    rng = Random(20261221 + seed)
    design = [[0, 0]] if seed % 2 == 0 else [[1, 0]]
    candidates = [[Fraction(rng.randrange(-2, 3), rng.randrange(1, 4)) for _ in range(2)]
                  for _ in range(6)]
    costs = [rng.randrange(4) for _ in candidates]
    setup_costs = [rng.randrange(3), rng.randrange(3)]
    setup_groups = [tuple(g for g in range(2) if rng.randrange(2)) for _ in candidates]
    conflicts = [pair for pair in combinations(range(6), 2) if rng.randrange(4) == 0]
    capacities = [rng.randrange(5), rng.randrange(5)]
    usage = [[rng.randrange(3), rng.randrange(3)] for _ in candidates]
    budget = None if seed % 5 == 0 else rng.randrange(9)

    def rank(rows):
        if any(a * d != b * c for (a, b), (c, d) in combinations(rows, 2)):
            return 2
        return int(any(a or b for a, b in rows))

    original = rank(design)
    achievable = original
    best = (-original, 0, 0, ())
    # Full enumeration, including dependent subsets, and a determinant oracle:
    # no production rank or pruning functions enter this reference.
    for mask in range(1 << len(candidates)):
        selected = tuple(i for i in range(len(candidates)) if mask & (1 << i))
        if any(a in selected and b in selected for a, b in conflicts):
            continue
        if any(sum(usage[i][j] for i in selected) > cap for j, cap in enumerate(capacities)):
            continue
        achieved = rank(design + [candidates[i] for i in selected])
        achievable = max(achievable, achieved)
        activated = {g for i in selected for g in setup_groups[i]}
        cost = sum(costs[i] for i in selected) + sum(setup_costs[g] for g in activated)
        if budget is None or cost <= budget:
            best = min(best, (-achieved, cost, len(selected), selected))
    kwargs = {"setup_groups": setup_groups, "setup_costs": setup_costs, "conflicts": conflicts,
                  "capacities": capacities, "usage": usage, "budget": budget}
    plan = plan_resource_rank_extension(design, candidates, costs, **kwargs)
    assert (plan.original_rank, plan.achievable_rank, plan.planned_rank, plan.stated_cost,
            plan.selected) == (original, achievable, -best[0], best[1], best[3])
    assert verify_resource_rank_extension(design, candidates, costs, plan, **kwargs)


def _prerequisite_problem(n, prerequisites=(), **overrides):
    options = {
        "prerequisites": list(prerequisites), "setup_groups": [()] * n,
        "setup_costs": [], "conflicts": [], "capacities": [], "usage": [[] for _ in range(n)],
    }
    options.update(overrides)
    return options


def _check_prerequisite_plan(design, candidates, costs, options):
    plan = plan_prerequisite_rank_extension(design, candidates, costs, **options)
    assert verify_prerequisite_rank_extension(design, candidates, costs, plan, **options)
    return plan


def test_dependent_prerequisite_is_not_discarded():
    design, candidates, costs = [[1, 0]], [[0, 1], [1, 0]], [2, 3]
    options = _prerequisite_problem(2, [(0, 1)])
    plan = _check_prerequisite_plan(design, candidates, costs, options)
    assert (plan.selected, plan.planned_rank, plan.stated_cost) == ((0, 1), 2, 5)
    assert not verify_prerequisite_rank_extension(
        design, candidates, costs, replace(plan, selected=(0,), stated_cost=2), **options,
    )


def test_transitive_reverse_order_zero_prerequisites_and_shared_setup():
    design = [[0, 0]]
    candidates = [[1, 0], [0, 1], [0, 0], [0, 0]]
    options = _prerequisite_problem(
        4, [(0, 2), (2, 3), (1, 3)], setup_groups=[(0,)] * 4, setup_costs=[5],
    )
    plan = _check_prerequisite_plan(design, candidates, [1, 1, 1, 1], options)
    assert (plan.selected, plan.planned_rank, plan.stated_cost) == ((0, 1, 2, 3), 2, 9)


@pytest.mark.parametrize("extra", [
    {"conflicts": [(0, 1)]},
    {"capacities": [1], "usage": [[1], [1]]},
    {"budget": 1},
])
def test_prerequisite_constraints_and_budget(extra):
    options = _prerequisite_problem(2, [(0, 1)], **extra)
    plan = _check_prerequisite_plan([[0]], [[1], [0]], [1, 1], options)
    assert plan.selected == ()
    assert plan.planned_rank == 0
    assert plan.achievable_rank == int("budget" in extra)


@pytest.mark.parametrize("edges", [
    [(0, 0)], [(0, 1), (1, 0)], [(0, 1), (0, 1)], [(0, 2)], [(True, 1)],
])
def test_invalid_edges_fail_closed(edges):
    design, candidates, costs = [[0]], [[1], [0]], [1, 1]
    plan = plan_prerequisite_rank_extension(design, candidates, costs, **_prerequisite_problem(2))
    options = _prerequisite_problem(2, edges)
    with pytest.raises(ValueError):
        plan_prerequisite_rank_extension(design, candidates, costs, **options)
    assert not verify_prerequisite_rank_extension(design, candidates, costs, plan, **options)


def test_tampering_and_search_exhaustion():
    design, candidates, costs = [[0, 0]], [[1, 0], [0, 1]], [1, 1]
    options = _prerequisite_problem(2)
    plan = _check_prerequisite_plan(design, candidates, costs, options)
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
    options = _prerequisite_problem(
        n, edges, setup_groups=[(rng.randrange(2),) for _ in range(n)],
        setup_costs=[2, 3], capacities=[4, 5],
        usage=[[rng.randrange(3), rng.randrange(3)] for _ in range(n)],
        conflicts=[(i, j) for i in range(n) for j in range(i) if rng.random() < 0.12],
        budget=rng.randrange(12),
    )
    _check_prerequisite_plan([[1, 0, 0]], candidates, [rng.randrange(5) for _ in range(n)], options)


@pytest.mark.parametrize("reverse", [False, True])
def test_prerequisite_verifier_propagates_32_candidate_chain(reverse):
    n = 32
    edges = [(i + 1, i) if reverse else (i, i + 1) for i in range(n - 1)]
    candidates = [[0] for _ in range(n)]
    candidates[-1 if reverse else 0] = [1]
    options = _prerequisite_problem(n, edges)
    plan = _check_prerequisite_plan([[0]], candidates, [1] * n,
                                    dict(options, node_limit=65))
    assert (plan.selected, plan.planned_rank, plan.stated_cost) == (tuple(range(n)), 1, n)
    with pytest.raises(RankSearchLimitError):
        verify_prerequisite_rank_extension([[0]], candidates, [1] * n, plan,
                                           **options, node_limit=64)
    assert not verify_prerequisite_rank_extension(
        [[0]], candidates, [1] * n, replace(plan, stated_cost=n - 1),
        **options, node_limit=65,
    )
    limited = _check_prerequisite_plan([[0]], candidates, [1] * n,
                                       dict(options, budget=n - 1, node_limit=65))
    assert (limited.selected, limited.planned_rank, limited.achievable_rank) == ((), 0, 1)


@pytest.mark.parametrize("seed", range(40))
def test_closed_subset_propagation_against_unpruned_mask_oracle(seed):
    from itertools import combinations

    from apedp_dyn.discovery_l2.identifiability_geometry import _verification_closed_subsets

    rng = Random(20261214 + seed)
    n = 8
    order = list(range(n))
    rng.shuffle(order)
    edges = [(a, b) for i, a in enumerate(order) for b in order[:i] if rng.random() < 0.25]
    conflicts = [pair for pair in combinations(range(n), 2) if rng.random() < 0.15]
    capacities = [rng.randrange(8), rng.randrange(8)]
    usage = [[rng.randrange(3), rng.randrange(3)] for _ in range(n)]
    expected = set()
    for mask in range(1 << n):
        chosen = tuple(i for i in range(n) if mask & (1 << i))
        if any(a in chosen and b not in chosen for a, b in edges):
            continue
        if any(a in chosen and b in chosen for a, b in conflicts):
            continue
        if any(sum(usage[i][j] for i in chosen) > cap for j, cap in enumerate(capacities)):
            continue
        expected.add(chosen)
    actual = list(_verification_closed_subsets(n, edges, conflicts, capacities, usage, 1024))
    assert len(actual) == len(set(actual))
    assert set(actual) == expected


def _logic_problem(n, **overrides):
    options = {
        "clauses": [], "minimum_usage": [], "setup_groups": [()] * n,
        "setup_costs": [], "conflicts": [], "capacities": [], "usage": [[] for _ in range(n)],
    }
    options.update(overrides)
    return options


def test_logic_and_or_and_conditional_exclusion():
    design = [[0, 0]]
    candidates = [[1, 0], [0, 1], [0, 0], [0, 0]]
    costs = [1, 2, 1, 1]
    options = _logic_problem(4, clauses=[(-1, 3), (-1, 2, 4), (-2, -4)])
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.selected, plan.planned_rank, plan.stated_cost) == ((0, 1, 2), 2, 4)
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)
    assert not verify_logic_rank_extension(
        design, candidates, costs, replace(plan, selected=(0, 1), stated_cost=3), **options,
    )


def test_logic_minimum_usage_keeps_zero_rank_measurements():
    design, candidates, costs = [[0]], [[0], [0], [1]], [1, 1, 4]
    options = _logic_problem(3, capacities=[2], minimum_usage=[2], usage=[[1], [1], [0]], budget=2)
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.selected, plan.planned_rank, plan.achievable_rank, plan.stated_cost) == ((0, 1), 0, 1, 2)
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)


@pytest.mark.parametrize("extra", [
    {"clauses": [(1,), (-1,)]},
    {"clauses": [(1,)], "budget": 0},
    {"capacities": [2], "minimum_usage": [2], "usage": [[1]]},
])
def test_logic_infeasible_does_not_return_empty_plan(extra):
    design, candidates, costs = [[0]], [[1]], [1]
    options = _logic_problem(1, **extra)
    with pytest.raises(RankConstraintInfeasibleError):
        plan_logic_rank_extension(design, candidates, costs, **options)
    plan = plan_logic_rank_extension(design, candidates, costs, **_logic_problem(1))
    assert not verify_logic_rank_extension(design, candidates, costs, plan, **options)


@pytest.mark.parametrize("extra", [
    {"clauses": [(0,)]}, {"clauses": [(2,)]}, {"clauses": [(True,)]},
    {"clauses": [(1, 1)]}, {"clauses": [()]}, {"clauses": [[1]]},
    {"minimum_usage": [1]}, {"capacities": [1], "minimum_usage": [2], "usage": [[1]]},
    {"capacities": [1], "minimum_usage": [True], "usage": [[1]]},
])
def test_logic_malformed_constraints_fail_closed(extra):
    design, candidates, costs = [[0]], [[1]], [1]
    valid = plan_logic_rank_extension(design, candidates, costs, **_logic_problem(1))
    options = _logic_problem(1, **extra)
    with pytest.raises(ValueError) as error:
        plan_logic_rank_extension(design, candidates, costs, **options)
    assert not isinstance(error.value, RankConstraintInfeasibleError)
    assert not verify_logic_rank_extension(design, candidates, costs, valid, **options)


def test_logic_32_mandatory_candidates_and_exhaustion():
    n = 32
    design, candidates, costs = [[0]], [[1]] + [[0]] * (n - 1), [1] * n
    options = _logic_problem(n, clauses=[(i + 1,) for i in range(n)])
    plan = plan_logic_rank_extension(design, candidates, costs, **options, node_limit=1)
    assert (plan.selected, plan.planned_rank, plan.stated_cost) == (tuple(range(n)), 1, n)
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options, node_limit=1)
    free = _logic_problem(1)
    valid = plan_logic_rank_extension([[0]], [[1]], [1], **free)
    with pytest.raises(RankSearchLimitError):
        plan_logic_rank_extension([[0]], [[1]], [1], **free, node_limit=1)
    with pytest.raises(RankSearchLimitError):
        verify_logic_rank_extension([[0]], [[1]], [1], valid, **free, node_limit=1)


@pytest.mark.parametrize("kind", ["chain", "minimum", "maximum", "conflict", "contradiction"])
def test_logic_forced_assignments_at_root(kind):
    n = 32
    design, candidates, costs = [[0]], [[1]] + [[0]] * (n - 1), [1] * n
    expected = tuple(range(n))
    if kind == "chain":
        options = _logic_problem(n, clauses=[(32,), *((-i - 1, i) for i in range(1, n))])
    elif kind == "minimum":
        options = _logic_problem(n, capacities=[32], minimum_usage=[32], usage=[[1]] * n)
    elif kind == "maximum":
        options = _logic_problem(n, capacities=[0], minimum_usage=[0], usage=[[1]] * n)
        expected = ()
    elif kind == "conflict":
        options = _logic_problem(n, clauses=[(1,)], conflicts=[(0, i) for i in range(1, n)])
        expected = (0,)
    else:
        options = _logic_problem(n, clauses=[(1,), (-1,)])
        with pytest.raises(RankConstraintInfeasibleError):
            plan_logic_rank_extension(design, candidates, costs, **options, node_limit=1)
        valid = plan_logic_rank_extension([[0]], [[1]], [1], **_logic_problem(1))
        assert not verify_logic_rank_extension(design, candidates, costs, valid, **options, node_limit=1)
        return
    plan = plan_logic_rank_extension(design, candidates, costs, **options, node_limit=1)
    assert plan.selected == expected
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options, node_limit=1)


def test_logic_empty_pool_and_tautology():
    empty = _logic_problem(0)
    plan = plan_logic_rank_extension([[1]], [], [], **empty, node_limit=1)
    assert (plan.selected, plan.original_rank, plan.achievable_rank, plan.stated_cost) == ((), 1, 1, 0)
    assert verify_logic_rank_extension([[1]], [], [], plan, **empty, node_limit=1)
    options = _logic_problem(1, clauses=[(1, -1)])
    assert plan_logic_rank_extension([[0]], [[1]], [0], **options).selected == (0,)


@pytest.mark.parametrize("seed", range(80))
def test_logic_plans_against_unpruned_determinant_oracle(seed):
    from itertools import combinations

    rng = Random(20261214 + seed)
    n = 6 + seed % 3
    design = [[0, 0]] if seed % 2 == 0 else [[1, 0]]
    candidates = [[Fraction(rng.randrange(-2, 3), rng.randrange(1, 4)) for _ in range(2)]
                  for _ in range(n)]
    costs = [rng.randrange(5) for _ in range(n)]
    setup_costs = [rng.randrange(4), rng.randrange(4)]
    setup_groups = [tuple(g for g in range(2) if rng.randrange(2)) for _ in range(n)]
    clauses = [tuple(rng.sample([*range(1, n + 1), *range(-n, 0)], rng.randrange(1, 4)))
               for _ in range(rng.randrange(7))]
    conflicts = [pair for pair in combinations(range(n), 2) if rng.randrange(6) == 0]
    capacities = [rng.randrange(7), rng.randrange(7)]
    minimum_usage = [rng.randrange(cap + 1) for cap in capacities]
    usage = [[rng.randrange(3), rng.randrange(3)] for _ in range(n)]
    budget = None if seed % 4 == 0 else rng.randrange(13)

    def rank(rows):
        if any(a * d != b * c for (a, b), (c, d) in combinations(rows, 2)):
            return 2
        return int(any(a or b for a, b in rows))

    original = rank(design)
    achievable = original
    best = None
    for mask in range(1 << n):
        selected = tuple(i for i in range(n) if mask & (1 << i))
        if not all(any((abs(lit) - 1 in selected) == (lit > 0) for lit in clause) for clause in clauses):
            continue
        if any(a in selected and b in selected for a, b in conflicts):
            continue
        if any(not low <= sum(usage[i][j] for i in selected) <= cap
               for j, (low, cap) in enumerate(zip(minimum_usage, capacities, strict=True))):
            continue
        activated = {g for i in selected for g in setup_groups[i]}
        cost = sum(costs[i] for i in selected) + sum(setup_costs[g] for g in activated)
        reached = rank([*design, *(candidates[i] for i in selected)])
        achievable = max(achievable, reached)
        score = (-reached, cost, len(selected), selected)
        if (budget is None or cost <= budget) and (best is None or score < best):
            best = score
    options = _logic_problem(n, clauses=clauses, setup_costs=setup_costs, setup_groups=setup_groups,
                             conflicts=conflicts, capacities=capacities, minimum_usage=minimum_usage,
                             usage=usage, budget=budget)
    if best is None:
        with pytest.raises(RankConstraintInfeasibleError):
            plan_logic_rank_extension(design, candidates, costs, **options)
        unconstrained = plan_logic_rank_extension(design, candidates, costs, **_logic_problem(n))
        assert not verify_logic_rank_extension(design, candidates, costs, unconstrained, **options)
        return
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.original_rank, plan.achievable_rank, plan.planned_rank, plan.stated_cost, plan.selected) == (
        original, achievable, -best[0], best[1], best[3],
    )
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)


def test_logic_verifier_rejects_corrupted_producer(monkeypatch):
    import sys

    module = sys.modules[plan_logic_rank_extension.__module__]
    design, candidates, costs = [[0]], [[1]], [1]
    options = _logic_problem(1)
    expected = plan_logic_rank_extension(design, candidates, costs, **options)

    def corrupt(*args, **kwargs):
        return iter([()])

    monkeypatch.setattr(module, "_logic_selections", corrupt)
    flawed = plan_logic_rank_extension(design, candidates, costs, **options)
    assert flawed != expected
    assert not verify_logic_rank_extension(design, candidates, costs, flawed, **options)

    def forbidden(*args, **kwargs):
        pytest.fail("verification called a producer helper")

    monkeypatch.setattr(module, "_logic_selections", forbidden)
    monkeypatch.setattr(module, "_extend_projected_basis", forbidden)
    assert verify_logic_rank_extension(design, candidates, costs, expected, **options)


def test_logic_objective_prunes_32_candidate_feasible_tree():
    n = 32
    design, candidates, costs = [[0]], [[1]] + [[0]] * (n - 1), [1] * n
    options = _logic_problem(n, clauses=[(1,)])
    plan = plan_logic_rank_extension(design, candidates, costs, **options, node_limit=63)
    assert (plan.selected, plan.planned_rank, plan.achievable_rank, plan.stated_cost) == (
        (0,), 1, 1, 1,
    )
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options, node_limit=63)


def test_logic_unaffordable_branch_still_contributes_achievable_rank():
    design = [[0, 0]]
    candidates, costs = [[1, 0], [0, 1], [1, 0]], [10, 0, 0]
    options = _logic_problem(3, clauses=[(-2, 1)], budget=0)
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.selected, plan.planned_rank, plan.achievable_rank, plan.stated_cost) == (
        (2,), 1, 2, 0,
    )
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)
    assert not verify_logic_rank_extension(
        design, candidates, costs, replace(plan, achievable_rank=1), **options,
    )


def test_logic_budget_rank_bound_handles_many_unaffordable_rank_gains():
    # Ten copies of each basis direction: rank three is achievable, but
    # every rank gain needs a new measurement and only one can be paid for.
    design = [[0, 0, 0]]
    candidates = [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 10
    costs = [1] * len(candidates)
    options = _logic_problem(len(candidates), budget=1)
    plan = plan_logic_rank_extension(design, candidates, costs, **options, node_limit=1_000)
    assert (plan.selected, plan.planned_rank, plan.achievable_rank, plan.stated_cost) == (
        (0,), 1, 3, 1,
    )
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options, node_limit=100)
    assert not verify_logic_rank_extension(
        design, candidates, costs, replace(plan, achievable_rank=1), **options, node_limit=100,
    )


def test_logic_planner_finds_rank_incumbent_on_grouped_duplicate_rows():
    design = [[0, 0, 0]]
    candidates = [[1, 0, 0]] * 10 + [[0, 1, 0]] * 10 + [[0, 0, 1]] * 10
    costs = [1] * len(candidates)
    options = _logic_problem(len(candidates), budget=1)
    plan = plan_logic_rank_extension(design, candidates, costs, **options, node_limit=150)
    assert (plan.original_rank, plan.achievable_rank, plan.planned_rank,
            plan.selected, plan.stated_cost, plan.columns) == (0, 3, 1, (0,), 1, 3)
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)


def test_logic_free_zero_cost_duplicate_rows_preserve_full_objective():
    design = [[0, 0, 0]]
    candidates = [[1, 0, 0]] * 16 + [[0, 1, 0]] * 8 + [[0, 0, 1]] * 8
    costs = [0] * 16 + [2] * 16
    options = _logic_problem(32, budget=2, node_limit=16)
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.original_rank, plan.achievable_rank, plan.planned_rank,
            plan.selected, plan.stated_cost, plan.columns) == (0, 3, 2, (0, 16), 2, 3)
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)
    for wrong in [(1, 16), (0, 17), (0, 24)]:
        assert not verify_logic_rank_extension(
            design, candidates, costs, replace(plan, selected=wrong), **options,
        )



def test_logic_proportional_neutral_rows_preserve_objective_at_tight_budget():
    design = [[0, 0, 0]]
    candidates = ([[(-1)**i * (i+1), 0, 0] for i in range(16)]
                  + [[0, Fraction(1, i+1), 0] for i in range(8)]
                  + [[0, 0, i+1] for i in range(8)])
    costs = [0] * 16 + [2] * 16
    options = _logic_problem(32, budget=2, node_limit=16)
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.original_rank, plan.achievable_rank, plan.planned_rank,
            plan.selected, plan.stated_cost, plan.columns) == (0, 3, 2, (0, 16), 2, 3)
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)
    for wrong in [(1, 16), (0, 17), (0, 24)]:
        assert not verify_logic_rank_extension(
            design, candidates, costs, replace(plan, selected=wrong), **options,
        )


def test_logic_proportional_rows_with_positive_resource_floor_are_not_collapsed():
    design = [[0, 0]]
    candidates = [[2, -4], [-1, 2], [0, 0]]
    options = _logic_problem(3, capacities=[2], minimum_usage=[2], usage=[[1], [1], [0]],
                             setup_groups=[(0,), (0,), ()], setup_costs=[1], budget=4)
    costs = [1, 2, 0]
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.selected, plan.planned_rank, plan.achievable_rank, plan.stated_cost) == ((0, 1), 1, 1, 4)
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)



def test_logic_same_span_least_resource_and_setup_subset_pruning():
    rows = ([[(-1)**i * (i+1), 0, 0] for i in range(16)]
            + [[0, Fraction(1, i+1), 0] for i in range(8)]
            + [[0, 0, i+1] for i in range(8)])
    keep = {0, 16, 24}
    options = _logic_problem(
        32, budget=2, node_limit=16,
        usage=[[0 if i in keep else i] for i in range(32)], capacities=[64], minimum_usage=[0],
        setup_groups=[() if i in keep else (0,) for i in range(32)], setup_costs=[1],
    )
    costs = [0] * 16 + [2] * 16
    design = [[0, 0, 0]]
    plan = plan_logic_rank_extension(design, rows, costs, **options)
    assert (plan.achievable_rank, plan.planned_rank, plan.selected, plan.stated_cost) == (3, 2, (0, 16), 2)
    assert verify_logic_rank_extension(design, rows, costs, plan, **options)
    assert not verify_logic_rank_extension(
        design, rows, costs, replace(plan, selected=(1, 16)), **options,
    )


def test_logic_same_span_incomparable_resource_alternatives_are_retained():
    rows = [[1, 0], [1, 0], [0, 1]]
    options = _logic_problem(3, clauses=[(3,)], capacities=[1, 1], minimum_usage=[0, 0],
                             usage=[[1, 0], [0, 1], [1, 0]])
    plan = plan_logic_rank_extension([[0, 0]], rows, [0, 0, 0], **options)
    assert (plan.planned_rank, plan.selected) == (2, (1, 2))
    assert verify_logic_rank_extension([[0, 0]], rows, [0, 0, 0], plan, **options)


@pytest.mark.parametrize("extra", [
    {"clauses": [(2,)]},
    {"capacities": [1], "minimum_usage": [1], "usage": [[0], [1]]},
    {"setup_groups": [(0,), ()], "setup_costs": [2]},
    {"clauses": [(3,)], "conflicts": [(0, 2)]},
])
def test_logic_duplicates_are_not_pruned_under_coupling(extra):
    n = 3 if "conflicts" in extra else 2
    design = [[0]]
    candidates, costs = [[1]] * n, [0, 1] + ([0] if n == 3 else [])
    expected = (2,) if n == 3 else (1,)
    options = _logic_problem(n, **extra)
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.achievable_rank, plan.planned_rank, plan.selected, plan.stated_cost) == (
        1, 1, expected, costs[expected[0]],
    )
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)


def test_logic_neutral_duplicates_with_unrelated_coupling():
    candidates = [[1, 0]] * 30 + [[0, 1], [0, 0]]
    costs = [1] * 30 + [0, 0]
    options = _logic_problem(
        32, clauses=[(31,)], conflicts=[(30, 31)],
        capacities=[1], minimum_usage=[1], usage=[[0]] * 30 + [[1], [0]],
        setup_groups=[(0,)] * 30 + [(), ()], setup_costs=[2],
        budget=3, node_limit=16,
    )
    plan = plan_logic_rank_extension([[0, 0]], candidates, costs, **options)
    assert (plan.selected, plan.planned_rank, plan.achievable_rank, plan.stated_cost) == (
        (0, 30), 2, 2, 3,
    )
    assert verify_logic_rank_extension([[0, 0]], candidates, costs, plan, **options)
    assert not verify_logic_rank_extension(
        [[0, 0]], candidates, costs, replace(plan, selected=(1, 30)), **options,
    )


def test_logic_duplicate_copies_can_both_be_required_by_resource_floor():
    options = _logic_problem(2, capacities=[2], minimum_usage=[2], usage=[[1], [1]],
                             setup_groups=[(0,), (0,)], setup_costs=[2], budget=3)
    plan = plan_logic_rank_extension([[0]], [[1], [1]], [0, 1], **options)
    assert (plan.selected, plan.planned_rank, plan.achievable_rank, plan.stated_cost) == ((0, 1), 1, 1, 3)
    assert verify_logic_rank_extension([[0]], [[1], [1]], [0, 1], plan, **options)

def test_logic_identical_nonzero_upper_only_usage_duplicates():
    rows = [[1, 0]] * 30 + [[0, 1], [0, 0]]
    costs = [1] * 30 + [0, 0]
    options = _logic_problem(32, clauses=[(31,)], conflicts=[(30, 31)],
        capacities=[30, 1], minimum_usage=[0, 1], usage=[[1, 0]] * 30 + [[0, 1], [0, 0]],
        setup_groups=[(0,)] * 30 + [(), ()], setup_costs=[2],
        budget=3, node_limit=16)
    plan = plan_logic_rank_extension([[0, 0]], rows, costs, **options)
    assert (plan.selected, plan.planned_rank, plan.achievable_rank, plan.stated_cost) == ((0, 30), 2, 2, 3)
    assert verify_logic_rank_extension([[0, 0]], rows, costs, plan, **options)


def test_logic_neutral_rows_in_same_quotient_over_fixed_design():
    design = [[1, 0, 0, 0]]
    candidates = ([[i, 1, 0, 0] for i in range(16)]
                  + [[i, 0, 1, 0] for i in range(8)]
                  + [[i, 0, 0, 1] for i in range(8)])
    costs = [0] * 16 + [2] * 16
    options = _logic_problem(32, budget=2, node_limit=16)
    plan = plan_logic_rank_extension(design, candidates, costs, **options)
    assert (plan.achievable_rank, plan.planned_rank, plan.selected, plan.stated_cost) == (4, 3, (0, 16), 2)
    assert verify_logic_rank_extension(design, candidates, costs, plan, **options)
    assert not verify_logic_rank_extension(
        design, candidates, costs, replace(plan, selected=(1, 16)), **options,
    )
