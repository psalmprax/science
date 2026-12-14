"""Exact prerequisite-aware rank extension (development diagnostics only).

Unlike the downward-closed resource planner, mandatory prerequisites may be
rank-dependent. Never discard such measurements solely because rank is unchanged.
"""
from fractions import Fraction

from .identifiability_geometry import (
    MAX_RESOURCE_SEARCH_NODES,
    RankExtensionPlan,
    RankSearchLimitError,
    _extend_projected_basis,
    _integer_rank,
    _resource_problem,
    _valid_indices,
)


def _prerequisite_order(
    size: int, prerequisites: list[tuple[int, int]],
) -> tuple[list[set[int]], list[int]]:
    """Edges are (dependent, required); reject cyclic or ambiguous graphs."""
    if type(prerequisites) is not list or len(prerequisites) > size * (size - 1):
        raise ValueError("invalid prerequisites")
    parents: list[set[int]] = [set() for _ in range(size)]
    for edge in prerequisites:
        if (type(edge) is not tuple or len(edge) != 2
                or any(type(i) is not int or not 0 <= i < size for i in edge)):
            raise ValueError("invalid prerequisite edge")
        dependent, required = edge
        if dependent == required or required in parents[dependent]:
            raise ValueError("self or duplicate prerequisite")
        parents[dependent].add(required)
    order: list[int] = []
    remaining = set(range(size))
    completed: set[int] = set()
    while remaining:
        ready = [i for i in remaining if parents[i] <= completed]
        if not ready:
            raise ValueError("cyclic prerequisites")
        i = min(ready)
        order.append(i)
        remaining.remove(i)
        completed.add(i)
    return parents, order


def plan_prerequisite_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], *, prerequisites: list[tuple[int, int]],
    setup_groups: list[tuple[int, ...]], setup_costs: list[int],
    conflicts: list[tuple[int, int]], capacities: list[int], usage: list[list[int]],
    budget: int | None = None, node_limit: int = MAX_RESOURCE_SEARCH_NODES,
) -> RankExtensionPlan:
    """Search prerequisite-closed feasible subsets in topological order.

    Achievable rank ignores budget, as in the resource planner. Planned rank
    maximizes rank, then minimizes cost, cardinality and sorted index tuple.
    Exhaustion raises; no incumbent is presented as an exact optimum.
    """
    base, rows, excluded = _resource_problem(
        design, candidates, costs, setup_groups, setup_costs, conflicts,
        capacities, usage, budget, node_limit,
    )
    parents, order = _prerequisite_order(len(rows), prerequisites)
    columns = len(base[0])
    basis: dict[int, list[Fraction]] = {}
    for row in base:
        extended = _extend_projected_basis(row, basis)
        if extended is not None:
            basis = extended
    original = len(basis)
    achievable = original
    best: tuple[int, int, int, tuple[int, ...]] = (-original, 0, 0, ())
    nodes = 0

    def visit(
        start: int, chosen: frozenset[int], active: frozenset[int],
        used: tuple[int, ...], cost: int, current: dict[int, list[Fraction]],
    ) -> None:
        nonlocal nodes, achievable, best
        nodes += 1
        if nodes > node_limit:
            raise RankSearchLimitError("prerequisite rank search node limit exceeded")
        rank = len(current)
        achievable = max(achievable, rank)
        score = (-rank, cost, len(chosen), tuple(sorted(chosen)))
        if (budget is None or cost <= budget) and score < best:
            best = score
        # Ignore all future joint constraints for a safe rank upper bound.
        upper = min(columns, rank + len(order) - start)
        if upper <= achievable and (
            upper < -best[0]
            or (budget is not None and cost > budget)
            or (upper == -best[0] and (
                cost > best[1] or (cost == best[1] and len(chosen) >= best[2])
            ))
        ):
            return
        for position in range(start, len(order)):
            i = order[position]
            if not parents[i] <= chosen or excluded[i].intersection(chosen):
                continue
            next_used = tuple(a + b for a, b in zip(used, usage[i], strict=True))
            if any(a > c for a, c in zip(next_used, capacities, strict=True)):
                continue
            groups = frozenset(setup_groups[i])
            charge = costs[i] + sum(setup_costs[g] for g in groups - active)
            extended = _extend_projected_basis(rows[i], current)
            # Even a zero vector can be required by a useful later row.
            visit(position + 1, chosen | {i}, active | groups, next_used,
                  cost + charge, current if extended is None else extended)

    visit(0, frozenset(), frozenset(), (0,) * len(capacities), 0, basis)
    return RankExtensionPlan(original, achievable, -best[0], best[3], best[1], columns)


def verify_prerequisite_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], plan: RankExtensionPlan, *, prerequisites: list[tuple[int, int]],
    setup_groups: list[tuple[int, ...]], setup_costs: list[int],
    conflicts: list[tuple[int, int]], capacities: list[int], usage: list[list[int]],
    budget: int | None = None, node_limit: int = MAX_RESOURCE_SEARCH_NODES,
) -> bool:
    """Independent exact subset oracle: no producer ordering or pruning.

    Verification is deliberately bounded by the full subset count. A large
    instance may be solved by the producer but remain uncertified.
    """
    try:
        base, rows, _ = _resource_problem(
            design, candidates, costs, setup_groups, setup_costs, conflicts,
            capacities, usage, budget, node_limit,
        )
        _prerequisite_order(len(rows), prerequisites)
    except ValueError:
        return False
    columns = len(base[0])
    original = _integer_rank(base, columns)
    if type(plan) is not RankExtensionPlan or any(type(v) is not int for v in (
        plan.original_rank, plan.achievable_rank, plan.planned_rank,
        plan.stated_cost, plan.columns,
    )):
        return False
    if (type(plan.selected) is not tuple
            or not _valid_indices(plan.selected, len(plan.selected), len(rows))
            or plan.selected != tuple(sorted(plan.selected))
            or plan.original_rank != original or plan.columns != columns
            or not original <= plan.planned_rank <= plan.achievable_rank <= columns
            or plan.stated_cost < 0):
        return False
    if (1 << len(rows)) > node_limit:
        raise RankSearchLimitError("prerequisite rank verification subset limit exceeded")
    best: tuple[int, int, int, tuple[int, ...]] = (-original, 0, 0, ())
    achievable = original
    for mask in range(1 << len(rows)):
        selected = tuple(i for i in range(len(rows)) if mask & (1 << i))
        chosen = set(selected)
        if any(a in chosen and b not in chosen for a, b in prerequisites):
            continue
        if any(a in chosen and b in chosen for a, b in conflicts):
            continue
        if any(sum(usage[i][j] for i in selected) > cap for j, cap in enumerate(capacities)):
            continue
        groups = {g for i in selected for g in setup_groups[i]}
        cost = sum(costs[i] for i in selected) + sum(setup_costs[g] for g in groups)
        rank = _integer_rank(base + [rows[i] for i in selected], columns)
        achievable = max(achievable, rank)
        score = (-rank, cost, len(selected), selected)
        if (budget is None or cost <= budget) and score < best:
            best = score
    return plan == RankExtensionPlan(original, achievable, -best[0], best[3], best[1], columns)
