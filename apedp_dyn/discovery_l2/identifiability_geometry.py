"""Experimental exact identifiability diagnostic for a fixed linear design.

For noiseless observations y = A theta, indistinguishable parameters differ
by a vector in ker(A). This does not establish practical or nonlinear
identifiability, model validity, causal truth, or scientific promotion.
"""
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import accumulate, combinations
from math import comb, gcd, lcm

MAX_ROWS = 32
MAX_COLUMNS = 16
MAX_ENTRY_BITS = 32


# Row denominator clearing makes each integer entry at most 16*32 bits.
# Hadamard/Leibniz bounds then bound every minor and Cramer numerator.
MAX_WITNESS_BITS = MAX_COLUMNS * (MAX_COLUMNS * MAX_ENTRY_BITS + MAX_COLUMNS.bit_length())


def _bounded_rational(value: int | Fraction) -> bool:
    if type(value) is int:
        return value.bit_length() <= MAX_ENTRY_BITS
    return (type(value) is Fraction and value.numerator.bit_length() <= MAX_ENTRY_BITS
            and value.denominator.bit_length() <= MAX_ENTRY_BITS)


def _checked_design(design: list[list[int | Fraction]]) -> list[list[Fraction]]:
    if type(design) is not list or not 1 <= len(design) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty rational design")
    if type(design[0]) is not list or not 1 <= len(design[0]) <= MAX_COLUMNS:
        raise ValueError("expected bounded nonempty rational design rows")
    columns = len(design[0])
    if any(type(row) is not list or len(row) != columns
           or not all(_bounded_rational(v) for v in row) for row in design):
        raise ValueError("expected rectangular bounded rational design")
    return [[Fraction(v) for v in row] for row in design]


@dataclass(frozen=True)
class LinearIdentifiability:
    rank: int
    columns: int
    pivots: tuple[int, ...]
    nullspace: tuple[tuple[Fraction, ...], ...]
    pivot_rows: tuple[int, ...]

    @property
    def nullity(self) -> int:
        return self.columns - self.rank

    @property
    def identifiable_coordinates(self) -> tuple[bool, ...]:
        """Whether each coordinate is fixed across all equivalent parameters."""
        return tuple(all(vector[j] == 0 for vector in self.nullspace)
                     for j in range(self.columns))

    def identifies_functional(self, coefficients: list[int | Fraction]) -> bool:
        """Whether a linear functional annihilates every null direction."""
        if (type(coefficients) is not list or len(coefficients) != self.columns
                or not all(_bounded_rational(c) for c in coefficients)):
            raise ValueError("expected bounded rational functional")
        return all(sum((c * v for c, v in zip(coefficients, direction, strict=True)),
                       Fraction(0)) == 0 for direction in self.nullspace)


def analyze_linear_identifiability(design: list[list[int | Fraction]]) -> LinearIdentifiability:
    """Compute exact rank and a rational nullspace basis by Gauss-Jordan elimination.

    Bounds are engineering limits for caller-supplied development matrices,
    not scientific acceptance thresholds. No data are loaded by this module.
    """
    rows = _checked_design(design)
    columns = len(rows[0])
    row_ids = list(range(len(rows)))
    pivots: list[int] = []
    for j in range(columns):
        k = len(pivots)
        pivot = next((i for i in range(k, len(rows)) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[k], rows[pivot] = rows[pivot], rows[k]
        row_ids[k], row_ids[pivot] = row_ids[pivot], row_ids[k]
        scale = rows[k][j]
        rows[k] = [v / scale for v in rows[k]]
        for i, row in enumerate(rows):
            if i != k and row[j]:
                factor = row[j]
                rows[i] = [v - factor * p for v, p in zip(row, rows[k], strict=True)]
        pivots.append(j)
        if len(pivots) == len(rows):
            break
    basis: list[tuple[Fraction, ...]] = []
    for j in range(columns):
        if j in pivots:
            continue
        vector = [Fraction(0)] * columns
        vector[j] = Fraction(1)
        for i, p in enumerate(pivots):
            vector[p] = -rows[i][j]
        basis.append(tuple(vector))
    return LinearIdentifiability(len(pivots), columns, tuple(pivots), tuple(basis),
                                 tuple(row_ids[:len(pivots)]))


def _nonzero_minor(minor: list[list[Fraction]]) -> bool:
    """Independent fraction-free Bareiss determinant nonzero check."""
    size = len(minor)
    if size == 0:
        return True  # determinant of the empty minor
    integers = []
    for row in minor:
        denominator = lcm(*(v.denominator for v in row))
        integers.append([v.numerator * (denominator // v.denominator) for v in row])
    previous = 1
    for k in range(size - 1):
        pivot = next((i for i in range(k, size) if integers[i][k]), None)
        if pivot is None:
            return False
        integers[k], integers[pivot] = integers[pivot], integers[k]
        diagonal = integers[k][k]
        for i in range(k + 1, size):
            for j in range(k + 1, size):
                numerator = diagonal * integers[i][j] - integers[i][k] * integers[k][j]
                quotient, remainder = divmod(numerator, previous)
                if remainder:
                    return False
                integers[i][j] = quotient
            integers[i][k] = 0
        previous = diagonal
    return integers[-1][-1] != 0


def _valid_indices(values: tuple[int, ...], length: int, limit: int) -> bool:
    return (type(values) is tuple and len(values) == length
            and all(type(v) is int and 0 <= v < limit for v in values)
            and len(set(values)) == length)


def verify_linear_identifiability(design: list[list[int | Fraction]], result: LinearIdentifiability) -> bool:
    """Check rank and complete kernel without trusting the producing elimination.

    A nonzero rank-sized minor proves the lower rank bound. Independent
    null vectors with an identity free-coordinate block prove the upper
    bound. Neither witness asserts that the supplied design is physically valid.
    """
    try:
        rows = _checked_design(design)
    except ValueError:
        return False
    columns = len(rows[0])
    if (type(result) is not LinearIdentifiability or type(result.rank) is not int
            or type(result.columns) is not int or result.columns != columns
            or not 0 <= result.rank <= min(len(rows), columns)):
        return False
    rank = result.rank
    if (not _valid_indices(result.pivots, rank, columns)
            or not _valid_indices(result.pivot_rows, rank, len(rows))
            or type(result.nullspace) is not tuple or len(result.nullspace) != columns - rank):
        return False
    free = [j for j in range(columns) if j not in result.pivots]
    for k, vector in enumerate(result.nullspace):
        if (type(vector) is not tuple or len(vector) != columns
                or any(type(v) is not Fraction or v.numerator.bit_length() > MAX_WITNESS_BITS
                       or v.denominator.bit_length() > MAX_WITNESS_BITS for v in vector)):
            return False
        if any(vector[j] != int(k == i) for i, j in enumerate(free)):
            return False
        if any(sum(a * b for a, b in zip(row, vector, strict=True)) != 0 for row in rows):
            return False
    return _nonzero_minor([[rows[i][j] for j in result.pivots] for i in result.pivot_rows])


@dataclass(frozen=True)
class RankExtensionPlan:
    """Development design plan; costs and measurement feasibility are caller assumptions."""

    original_rank: int
    achievable_rank: int
    planned_rank: int
    selected: tuple[int, ...]
    stated_cost: int
    columns: int

    @property
    def unresolved_dimensions(self) -> int:
        return self.columns - self.planned_rank


def _checked_candidates(
    candidates: list[list[int | Fraction]], costs: list[int], budget: int | None, columns: int,
) -> list[list[Fraction]]:
    if type(candidates) is not list or len(candidates) > MAX_ROWS:
        raise ValueError("expected bounded candidate measurements")
    rows = _checked_design(candidates) if candidates else []
    if rows and len(rows[0]) != columns:
        raise ValueError("candidate measurement width differs from design")
    if (type(costs) is not list or len(costs) != len(rows)
            or any(type(c) is not int or c < 0 or c.bit_length() > MAX_ENTRY_BITS for c in costs)):
        raise ValueError("expected bounded nonnegative integer costs")
    if budget is not None and (type(budget) is not int or budget < 0
                               or budget > MAX_ROWS * ((1 << MAX_ENTRY_BITS) - 1)):
        raise ValueError("invalid stated budget")
    return rows


def plan_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], *, budget: int | None = None,
) -> RankExtensionPlan:
    """Maximize exact rank within stated additive costs; minimize cost for that rank.

    All candidate measurement rows are assumed individually feasible and
    freely combinable. Independent projected rows form a linear matroid;
    cost-ordered greedy gives a minimum-cost independent set of every size.
    Zero-cost measurements are allowed.
    No claim about physical experiment feasibility, noise, or measured costs.
    """
    base = analyze_linear_identifiability(design)
    rows = _checked_candidates(candidates, costs, budget, base.columns)
    # Each candidate acts on the unresolved parameter directions, so a
    # projected zero row cannot increase rank. This avoids enlarging the
    # original matrix beyond the input dimension cap.
    projected = [[sum((a * v for a, v in zip(row, direction, strict=True)), Fraction(0))
                  for direction in base.nullspace] for row in rows]
    echelon: dict[int, list[Fraction]] = {}
    selected: list[int] = []
    stated_cost = 0
    for index in sorted(range(len(rows)), key=lambda i: (costs[i], i)):
        vector = projected[index]
        for existing_pivot, witness in sorted(echelon.items()):
            factor = vector[existing_pivot]
            if factor:
                vector = [v - factor * w for v, w in zip(vector, witness, strict=True)]
        pivot = next((j for j, v in enumerate(vector) if v), None)
        if pivot is None:
            continue
        scale = vector[pivot]
        echelon[pivot] = [v / scale for v in vector]
        if budget is None or stated_cost + costs[index] <= budget:
            selected.append(index)
            stated_cost += costs[index]
    return RankExtensionPlan(base.rank, base.rank + len(echelon), base.rank + len(selected),
                             tuple(selected), stated_cost, base.columns)


def _integer_rank(rows: list[list[Fraction]], columns: int) -> int:
    """Independent exact rank by integer cross-multiplication and gcd reduction."""
    def primitive(row: list[int]) -> list[int]:
        divisor = gcd(*row)
        return [v // divisor for v in row] if divisor else row

    matrix: list[list[int]] = []
    for row in rows:
        denominator = lcm(*(v.denominator for v in row))
        matrix.append(primitive([v.numerator * (denominator // v.denominator) for v in row]))
    rank = 0
    for j in range(columns):
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][j]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        witness = matrix[rank]
        for i in range(rank + 1, len(matrix)):
            factor = matrix[i][j]
            if factor:
                matrix[i] = primitive([witness[j] * v - factor * w
                                       for v, w in zip(matrix[i], witness, strict=True)])
        rank += 1
    return rank


def verify_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], plan: RankExtensionPlan, *, budget: int | None = None,
) -> bool:
    """Verify rank, feasibility and cost optimality without calling the planner.

    Cost-prefix ranks determine the minimum cost of every independent-set
    cardinality in the contracted linear matroid. Any optimal independent
    selection is accepted; tie-breaking order is not a certificate condition.
    Only stated additive costs and mathematical feasibility are checked.
    """
    try:
        base = _checked_design(design)
        columns = len(base[0])
        rows = _checked_candidates(candidates, costs, budget, columns)
    except ValueError:
        return False
    if type(plan) is not RankExtensionPlan:
        return False
    if any(type(value) is not int for value in (
        plan.original_rank, plan.achievable_rank, plan.planned_rank, plan.stated_cost, plan.columns,
    )):
        return False
    if (plan.columns != columns
            or not 0 <= plan.original_rank <= plan.planned_rank <= plan.achievable_rank <= columns
            or not _valid_indices(plan.selected, plan.planned_rank - plan.original_rank, len(rows))):
        return False
    cost = sum(costs[i] for i in plan.selected)
    if cost != plan.stated_cost or (budget is not None and cost > budget):
        return False
    original = _integer_rank(base, columns)
    if (plan.original_rank != original
            or _integer_rank(base + [rows[i] for i in plan.selected], columns) != plan.planned_rank):
        return False
    # Each rank increment at a cost level contributes that cost to the
    # minimum-cost basis prefix. This derives the optimum from whole-prefix
    # ranks, not from the planner's chosen sequence or projected row basis.
    previous = original
    minimum_cost = 0
    affordable_rank = original
    affordable_cost = 0
    prefix = list(base)
    for level in sorted(set(costs)):
        prefix.extend(row for row, c in zip(rows, costs, strict=True) if c == level)
        current = _integer_rank(prefix, columns)
        for _ in range(current - previous):
            minimum_cost += level
            if budget is None or minimum_cost <= budget:
                affordable_rank += 1
                affordable_cost = minimum_cost
        previous = current
    return (plan.achievable_rank == previous and plan.planned_rank == affordable_rank
            and plan.stated_cost == affordable_cost)


# Exact enumeration is deliberately bounded; this is not a general MILP solver.
MAX_CONSTRAINED_CANDIDATES = 10


def _checked_constraints(
    size: int, setup_ids: list[int | None], setup_costs: list[int],
    conflicts: list[tuple[int, int]],
) -> tuple[frozenset[int], ...]:
    if (type(setup_costs) is not list or len(setup_costs) > size
            or any(type(c) is not int or c < 0 or c.bit_length() > MAX_ENTRY_BITS for c in setup_costs)):
        raise ValueError("invalid setup costs")
    if (type(setup_ids) is not list or len(setup_ids) != size
            or any(g is not None and (type(g) is not int or not 0 <= g < len(setup_costs))
                   for g in setup_ids)):
        raise ValueError("invalid setup identifiers")
    if type(conflicts) is not list or len(conflicts) > size * (size - 1) // 2:
        raise ValueError("invalid measurement conflicts")
    excluded: list[set[int]] = [set() for _ in range(size)]
    for pair in conflicts:
        if (type(pair) is not tuple or len(pair) != 2
                or any(type(i) is not int or not 0 <= i < size for i in pair)):
            raise ValueError("invalid conflict pair")
        a, b = pair
        if a == b or b in excluded[a]:
            raise ValueError("self or duplicate conflict")
        excluded[a].add(b)
        excluded[b].add(a)
    return tuple(frozenset(items) for items in excluded)


def plan_constrained_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], *, setup_ids: list[int | None], setup_costs: list[int],
    conflicts: list[tuple[int, int]], budget: int | None = None,
) -> RankExtensionPlan:
    """Exact bounded rank maximization with shared setup costs and pair conflicts.

    Among maximum affordable ranks, minimize stated cost, then number of rows,
    then lexicographic indices. Achievable rank ignores budget, not conflicts.
    Setup costs are charged once per activated group; all costs are nonnegative.
    Only individually feasible supplied measurements may be considered.
    """
    if type(candidates) is not list or len(candidates) > MAX_CONSTRAINED_CANDIDATES:
        raise ValueError("too many constrained measurements")
    base = analyze_linear_identifiability(design)
    rows = _checked_candidates(candidates, costs, budget, base.columns)
    excluded = _checked_constraints(len(rows), setup_ids, setup_costs, conflicts)
    projected = [[sum((a * v for a, v in zip(row, direction, strict=True)), Fraction(0))
                  for direction in base.nullspace] for row in rows]
    best: tuple[int, int, int, tuple[int, ...]] = (-base.rank, 0, 0, ())
    achievable = base.rank

    def visit(start: int, selected: tuple[int, ...], active: frozenset[int],
              cost: int, basis: dict[int, list[Fraction]]) -> None:
        nonlocal best, achievable
        rank = base.rank + len(basis)
        achievable = max(achievable, rank)
        score = (-rank, cost, len(selected), selected)
        if (budget is None or cost <= budget) and score < best:
            best = score
        for i in range(start, len(rows)):
            if excluded[i].intersection(selected):
                continue
            vector = projected[i]
            for existing_pivot, witness in sorted(basis.items()):
                factor = vector[existing_pivot]
                if factor:
                    vector = [v - factor * w for v, w in zip(vector, witness, strict=True)]
            pivot = next((j for j, v in enumerate(vector) if v), None)
            if pivot is None:
                # Removing redundant rows cannot increase nonnegative setup or
                # marginal costs, create conflicts, or reduce achievable rank.
                continue
            group = setup_ids[i]
            extra = 0 if group is None or group in active else setup_costs[group]
            next_active = active if group is None else active | {group}
            visit(i + 1, (*selected, i), next_active, cost + costs[i] + extra,
                  {**basis, pivot: [v / vector[pivot] for v in vector]})

    visit(0, (), frozenset(), 0, {})
    return RankExtensionPlan(base.rank, achievable, -best[0], best[3], best[1], base.columns)


def verify_constrained_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], plan: RankExtensionPlan, *, setup_ids: list[int | None],
    setup_costs: list[int], conflicts: list[tuple[int, int]], budget: int | None = None,
) -> bool:
    """Check every feasible subset using integer rank on original designs.

    Unlike the producer, this includes redundant subsets and does not project
    onto a computed kernel. Only a bounded finite optimization is certified.
    """
    try:
        if type(candidates) is not list or len(candidates) > MAX_CONSTRAINED_CANDIDATES:
            return False
        base = _checked_design(design)
        columns = len(base[0])
        rows = _checked_candidates(candidates, costs, budget, columns)
        _checked_constraints(len(rows), setup_ids, setup_costs, conflicts)
    except ValueError:
        return False
    if type(plan) is not RankExtensionPlan or any(type(v) is not int for v in (
        plan.original_rank, plan.achievable_rank, plan.planned_rank, plan.stated_cost, plan.columns,
    )):
        return False
    original = _integer_rank(base, columns)
    achievable = original
    best: tuple[int, int, int, tuple[int, ...]] = (-original, 0, 0, ())
    for mask in range(1, 1 << len(rows)):
        if any(mask & (1 << a) and mask & (1 << b) for a, b in conflicts):
            continue
        selected = tuple(i for i in range(len(rows)) if mask & (1 << i))
        groups = {setup_ids[i] for i in selected}
        cost = sum(costs[i] for i in selected) + sum(setup_costs[g] for g in groups if g is not None)
        rank = _integer_rank(base + [rows[i] for i in selected], columns)
        achievable = max(achievable, rank)
        score = (-rank, cost, len(selected), selected)
        if (budget is None or cost <= budget) and score < best:
            best = score
    # Exact types before equality prevent bools impersonating integer indices.
    return (_valid_indices(plan.selected, len(best[3]), len(rows))
            and plan == RankExtensionPlan(original, achievable, -best[0], best[3], best[1], columns))


# Node limits bound the work of exact search; exhaustion never certifies a plan.
MAX_RESOURCE_SEARCH_NODES = 100_000


class RankSearchLimitError(RuntimeError):
    """The exact search exceeded its node allowance; optimality is unknown."""


def _resource_problem(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], setup_groups: list[tuple[int, ...]], setup_costs: list[int],
    conflicts: list[tuple[int, int]], capacities: list[int], usage: list[list[int]],
    budget: int | None, node_limit: int,
) -> tuple[list[list[Fraction]], list[list[Fraction]], tuple[frozenset[int], ...]]:
    base = _checked_design(design)
    rows = _checked_candidates(candidates, costs, None, len(base[0]))
    size = len(rows)
    excluded = _checked_constraints(size, [None] * size, [], conflicts)

    def nonnegative(values: list[int]) -> bool:
        return all(type(v) is int and v >= 0 and v.bit_length() <= MAX_ENTRY_BITS for v in values)

    if (type(setup_costs) is not list or len(setup_costs) > MAX_ROWS
            or not nonnegative(setup_costs)):
        raise ValueError("invalid resource setup costs")
    if (type(setup_groups) is not list or len(setup_groups) != size
            or any(type(g) is not tuple or len(g) > len(setup_costs)
                   or not _valid_indices(g, len(g), len(setup_costs)) for g in setup_groups)):
        raise ValueError("invalid resource setup groups")
    if (type(capacities) is not list or len(capacities) > MAX_ROWS or not nonnegative(capacities)
            or type(usage) is not list or len(usage) != size
            or any(type(row) is not list or len(row) != len(capacities)
                   or not nonnegative(row) for row in usage)):
        raise ValueError("invalid resource capacities or usage")
    if budget is not None and (type(budget) is not int or budget < 0
                               or budget > 2 * MAX_ROWS * ((1 << MAX_ENTRY_BITS) - 1)):
        raise ValueError("invalid resource budget")
    if type(node_limit) is not int or not 1 <= node_limit <= MAX_RESOURCE_SEARCH_NODES:
        raise ValueError("invalid node limit")
    return base, rows, excluded


def _extend_projected_basis(
    vector: list[Fraction], basis: dict[int, list[Fraction]],
) -> dict[int, list[Fraction]] | None:
    for existing_pivot, witness in sorted(basis.items()):
        factor = vector[existing_pivot]
        if factor:
            vector = [v - factor * w for v, w in zip(vector, witness, strict=True)]
    pivot = next((j for j, v in enumerate(vector) if v), None)
    if pivot is None:
        return None
    return {**basis, pivot: [v / vector[pivot] for v in vector]}


def _capacity_rank_upper(
    rank: int, upper: int, available: list[int], remaining: tuple[int, ...],
    usage: list[list[int]],
) -> int:
    """Relax each capacity separately: k extra rows need k cheapest usages."""
    extra = upper - rank
    for j, capacity in enumerate(remaining):
        consumed = 0
        count = 0
        for amount in sorted(usage[i][j] for i in available):
            if consumed + amount > capacity:
                break
            consumed += amount
            count += 1
        extra = min(extra, count)
    return rank + extra


def _conflict_rank_upper(
    rank: int, upper: int, available: list[int], excluded: tuple[frozenset[int], ...],
) -> int:
    """Partition available rows into conflict cliques; take at most one per clique."""
    cliques: list[set[int]] = []
    for i in available:
        for clique in cliques:
            if clique <= excluded[i]:
                clique.add(i)
                break
        else:
            cliques.append({i})
    return min(upper, rank + len(cliques))


def _can_improve_rank_score(
    rank: int, upper: int, cost: int, selected: tuple[int, ...], available: list[int],
    costs: list[int], budget: int | None, best: tuple[int, int, int, tuple[int, ...]],
) -> bool:
    """Optimistic bound: ignore future setup charges and all joint constraints."""
    if budget is not None and cost > budget:
        return False
    cheap = sorted(costs[i] for i in available)
    target = -best[0]
    if upper < target:
        return False
    # Rank improvement needs at least this many more independent rows.
    if upper > target:
        need = max(0, target + 1 - rank)
        if budget is None or cost + sum(cheap[:need]) <= budget:
            return True
    need = max(0, target - rank)
    lower_cost = cost + sum(cheap[:need])
    if budget is not None and lower_cost > budget:
        return False
    # Earliest possible suffix is a lower bound for all actual index tuples.
    return (-target, lower_cost, len(selected) + need, (*selected, *available[:need])) < best


def plan_resource_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], *, setup_groups: list[tuple[int, ...]], setup_costs: list[int],
    conflicts: list[tuple[int, int]], capacities: list[int], usage: list[list[int]],
    budget: int | None = None, node_limit: int = MAX_RESOURCE_SEARCH_NODES,
) -> RankExtensionPlan:
    """Exact branch-and-bound for downward-closed capacity and conflict constraints.

    Up to 32 rows, 32 setup groups and 32 resources. A row may activate several
    setup groups. Usage is additive and nonnegative. Rank, cost, row count and
    index order are optimized lexicographically as in the smaller planner.
    Search exhaustion raises RankSearchLimitError, never an uncertified optimum.
    """
    _, rows, excluded = _resource_problem(design, candidates, costs, setup_groups,
                                         setup_costs, conflicts, capacities, usage, budget, node_limit)
    base = analyze_linear_identifiability(design)
    projected = [[sum((a * v for a, v in zip(row, direction, strict=True)), Fraction(0))
                  for direction in base.nullspace] for row in rows]
    best: tuple[int, int, int, tuple[int, ...]] = (-base.rank, 0, 0, ())
    achievable = base.rank
    nodes = 0

    def visit(start: int, selected: tuple[int, ...], active: frozenset[int],
              used: tuple[int, ...], cost: int, basis: dict[int, list[Fraction]]) -> None:
        nonlocal best, achievable, nodes
        nodes += 1
        if nodes > node_limit:
            raise RankSearchLimitError("resource rank search node limit exceeded")
        rank = base.rank + len(basis)
        achievable = max(achievable, rank)
        score = (-rank, cost, len(selected), selected)
        if (budget is None or cost <= budget) and score < best:
            best = score
        available = [i for i in range(start, len(rows)) if not excluded[i].intersection(selected)
                     and all(a + b <= c for a, b, c in zip(used, usage[i], capacities, strict=True))]
        # Relax joint feasibility to bound rank from above, exactly.
        relaxed = basis
        for i in available:
            extended = _extend_projected_basis(projected[i], relaxed)
            if extended is not None:
                relaxed = extended
        upper = _capacity_rank_upper(rank, base.rank + len(relaxed), available,
                                     tuple(c - a for a, c in zip(used, capacities, strict=True)), usage)
        upper = _conflict_rank_upper(rank, upper, available, excluded)
        if upper <= achievable and not _can_improve_rank_score(rank, upper, cost, selected,
                                                               available, costs, budget, best):
            return
        for i in available:
            extended = _extend_projected_basis(projected[i], basis)
            if extended is None:
                continue  # Removing a dependent row preserves downward-closed feasibility.
            groups = frozenset(setup_groups[i])
            extra = sum(setup_costs[g] for g in groups - active)
            visit(i + 1, (*selected, i), active | groups,
                  tuple(a + b for a, b in zip(used, usage[i], strict=True)),
                  cost + costs[i] + extra, extended)

    visit(0, (), frozenset(), (0,) * len(capacities), 0, {})
    return RankExtensionPlan(base.rank, achievable, -best[0], best[3], best[1], base.columns)


def _verification_extra_rows(
    available: list[int], remaining: tuple[int, ...], usage: list[list[int]],
    conflicts: list[tuple[int, int]],
) -> int:
    """Independent cardinality relaxation; never call producer pruning helpers."""
    # Partition by repeatedly extracting a clique, rather than first-fit insertion.
    edges = {frozenset(pair) for pair in conflicts}
    pending = set(available)
    groups = 0
    while pending:
        clique: set[int] = set()
        for i in sorted(pending, reverse=True):
            if all(frozenset((i, j)) in edges for j in clique):
                clique.add(i)
        pending.difference_update(clique)
        groups += 1
    bound = groups
    for j, capacity in enumerate(remaining):
        totals = accumulate(sorted(usage[i][j] for i in available))
        bound = min(bound, sum(total <= capacity for total in totals))
    return bound


def _verification_can_beat(
    rank: int, upper: int, cost: int, selected: tuple[int, ...], available: list[int],
    costs: list[int], budget: int | None, claimed: tuple[int, int, int, tuple[int, ...]],
) -> bool:
    """Test optimistic scores at every possible additional cardinality."""
    # For k independent additions, even the k cheapest marginal charges and
    # earliest k indices cannot beat an optimum if this lower score cannot.
    totals = accumulate(sorted(costs[i] for i in available), initial=cost)
    for k, lower in enumerate(totals):
        if k > upper - rank or (budget is not None and lower > budget):
            break
        optimistic = (-(rank + k), lower, len(selected) + k, (*selected, *available[:k]))
        if optimistic < claimed:
            return True
    return False


def verify_resource_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], plan: RankExtensionPlan, *, setup_groups: list[tuple[int, ...]],
    setup_costs: list[int], conflicts: list[tuple[int, int]], capacities: list[int],
    usage: list[list[int]], budget: int | None = None,
    node_limit: int = MAX_RESOURCE_SEARCH_NODES,
) -> bool:
    """Check a plan by a separate original-matrix search, not the producer.

    Reject incorrect plans. Exhaustion raises RankSearchLimitError rather than
    returning a misleading true or false. Computes bounds separately using
    clique extraction and cardinality scores; shares input validation only.
    """
    try:
        base, rows, _ = _resource_problem(design, candidates, costs, setup_groups,
                                          setup_costs, conflicts, capacities, usage, budget, node_limit)
    except ValueError:
        return False
    columns = len(base[0])
    original = _integer_rank(base, columns)
    if type(plan) is not RankExtensionPlan or any(type(v) is not int for v in (
        plan.original_rank, plan.achievable_rank, plan.planned_rank, plan.stated_cost, plan.columns,
    )):
        return False
    if (plan.columns != columns or plan.original_rank != original
            or not original <= plan.planned_rank <= plan.achievable_rank <= columns
            or not _valid_indices(plan.selected, plan.planned_rank - original, len(rows))
            or tuple(sorted(plan.selected)) != plan.selected):
        return False

    def feasible(selected: tuple[int, ...]) -> bool:
        chosen = set(selected)
        return (not any(a in chosen and b in chosen for a, b in conflicts)
                and all(sum(usage[i][j] for i in selected) <= c for j, c in enumerate(capacities)))

    def cost_of(selected: tuple[int, ...]) -> int:
        groups = {g for i in selected for g in setup_groups[i]}
        return sum(costs[i] for i in selected) + sum(setup_costs[g] for g in groups)

    if (not feasible(plan.selected) or cost_of(plan.selected) != plan.stated_cost
            or (budget is not None and plan.stated_cost > budget)
            or _integer_rank(base + [rows[i] for i in plan.selected], columns) != plan.planned_rank):
        return False
    claimed = (-plan.planned_rank, plan.stated_cost, len(plan.selected), plan.selected)
    witnessed = plan.planned_rank
    nodes = 0

    def check(start: int, selected: tuple[int, ...], rank: int) -> bool:
        nonlocal nodes, witnessed
        nodes += 1
        if nodes > node_limit:
            raise RankSearchLimitError("resource rank verification node limit exceeded")
        witnessed = max(witnessed, rank)
        cost = cost_of(selected)
        if rank > plan.achievable_rank or ((budget is None or cost <= budget)
                                          and (-rank, cost, len(selected), selected) < claimed):
            return False
        available = [i for i in range(start, len(rows)) if feasible((*selected, i))]
        matrix = base + [rows[i] for i in selected]
        remaining = tuple(c - sum(usage[i][j] for i in selected) for j, c in enumerate(capacities))
        upper = min(_integer_rank(matrix + [rows[i] for i in available], columns),
                    rank + _verification_extra_rows(available, remaining, usage, conflicts))
        if upper <= witnessed and not _verification_can_beat(rank, upper, cost, selected,
                                                              available, costs, budget, claimed):
            return True
        for i in available:
            next_rank = _integer_rank([*matrix, rows[i]], columns)
            if next_rank > rank and not check(i + 1, (*selected, i), next_rank):
                return False
        return True

    return check(0, (), original) and witnessed == plan.achievable_rank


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


def _verification_closed_subsets(
    size: int, prerequisites: list[tuple[int, int]], conflicts: list[tuple[int, int]],
    capacities: list[int], usage: list[list[int]], node_limit: int,
) -> Iterator[tuple[int, ...]]:
    """Enumerate feasible closed subsets via independent bitset propagation."""
    ancestors = [1 << i for i in range(size)]
    for dependent, required in prerequisites:
        ancestors[dependent] |= 1 << required
    for k in range(size):
        for i in range(size):
            if ancestors[i] & (1 << k):
                ancestors[i] |= ancestors[k]
    descendants = [sum(1 << j for j in range(size) if ancestors[j] & (1 << i))
                   for i in range(size)]
    full = (1 << size) - 1
    nodes = 0

    def visit(included: int, omitted: int) -> Iterator[tuple[int, ...]]:
        nonlocal nodes
        nodes += 1
        if nodes > node_limit:
            raise RankSearchLimitError("prerequisite rank verification node limit exceeded")
        selected = tuple(i for i in range(size) if included & (1 << i))
        if any(included & (1 << a) and included & (1 << b) for a, b in conflicts):
            return
        if any(sum(usage[i][j] for i in selected) > cap for j, cap in enumerate(capacities)):
            return
        undecided = full & ~(included | omitted)
        if not undecided:
            yield selected
            return
        i = (undecided & -undecided).bit_length() - 1
        # All supersets containing i require its ancestors; all subsets omitting
        # i also omit its descendants. The branches partition the possibilities.
        if not ancestors[i] & omitted:
            yield from visit(included | ancestors[i], omitted)
        if not descendants[i] & included:
            yield from visit(included, omitted | descendants[i])

    yield from visit(0, 0)


def verify_prerequisite_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], plan: RankExtensionPlan, *, prerequisites: list[tuple[int, int]],
    setup_groups: list[tuple[int, ...]], setup_costs: list[int],
    conflicts: list[tuple[int, int]], capacities: list[int], usage: list[list[int]],
    budget: int | None = None, node_limit: int = MAX_RESOURCE_SEARCH_NODES,
) -> bool:
    """Independent exact closed-subset search: no producer ordering or pruning.

    The limit counts visited decision nodes, not theoretical subsets. A large
    instance may still exhaust and remain uncertified.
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
    best: tuple[int, int, int, tuple[int, ...]] = (-original, 0, 0, ())
    achievable = original
    for selected in _verification_closed_subsets(
        len(rows), prerequisites, conflicts, capacities, usage, node_limit,
    ):
        groups = {g for i in selected for g in setup_groups[i]}
        cost = sum(costs[i] for i in selected) + sum(setup_costs[g] for g in groups)
        rank = _integer_rank(base + [rows[i] for i in selected], columns)
        achievable = max(achievable, rank)
        score = (-rank, cost, len(selected), selected)
        if (budget is None or cost <= budget) and score < best:
            best = score
    return plan == RankExtensionPlan(original, achievable, -best[0], best[3], best[1], columns)


class RankConstraintInfeasibleError(ValueError):
    """No feasible selection exists within the stated budget."""


def _checked_logic_constraints(
    size: int, clauses: list[tuple[int, ...]], minimum_usage: list[int], capacities: list[int],
) -> None:
    if type(clauses) is not list or len(clauses) > MAX_ROWS * MAX_ROWS:
        raise ValueError("invalid logic clauses")
    for clause in clauses:
        if (type(clause) is not tuple or not 1 <= len(clause) <= 2 * size
                or any(type(lit) is not int or not 1 <= abs(lit) <= size for lit in clause)
                or len(set(clause)) != len(clause)):
            raise ValueError("invalid signed clause literals")
    if (type(minimum_usage) is not list or len(minimum_usage) != len(capacities)
            or any(type(low) is not int or not 0 <= low <= cap
                   for low, cap in zip(minimum_usage, capacities, strict=True))):
        raise ValueError("invalid minimum resource usage")


def _logic_selections(
    size: int, clauses: list[tuple[int, ...]], excluded: tuple[frozenset[int], ...],
    capacities: list[int], minimum_usage: list[int], usage: list[list[int]], node_limit: int,
    *, prune: Callable[[tuple[int, ...], tuple[int, ...]], bool] | None = None,
    prefer_include: Callable[[tuple[int, ...], int], bool] | None = None,
    initial_omitted: frozenset[int] = frozenset(),
) -> Iterator[tuple[int, ...]]:
    """Forward set-based search with forced-assignment propagation."""
    nodes = 0
    universe = frozenset(range(size))

    def visit(chosen: frozenset[int], omitted: frozenset[int]) -> Iterator[tuple[int, ...]]:
        nonlocal nodes
        nodes += 1
        if nodes > node_limit:
            raise RankSearchLimitError("logic rank search node limit exceeded")
        while True:
            if chosen & omitted:
                return
            unknown = universe - chosen - omitted
            include: set[int] = set()
            exclude: set[int] = set()
            for i in chosen:
                if excluded[i] & chosen:
                    return
                exclude.update(excluded[i] & unknown)
            for clause in clauses:
                if any((lit > 0 and abs(lit) - 1 in chosen)
                       or (lit < 0 and abs(lit) - 1 in omitted) for lit in clause):
                    continue
                remaining = [lit for lit in clause if abs(lit) - 1 in unknown]
                if not remaining:
                    return
                if len(remaining) == 1:
                    lit = remaining[0]
                    (include if lit > 0 else exclude).add(abs(lit) - 1)
            for j, cap in enumerate(capacities):
                used = sum(usage[i][j] for i in chosen)
                possible = used + sum(usage[i][j] for i in unknown)
                if used > cap or possible < minimum_usage[j]:
                    return
                for i in unknown:
                    if used + usage[i][j] > cap:
                        exclude.add(i)
                    if possible - usage[i][j] < minimum_usage[j]:
                        include.add(i)
            if include & exclude:
                return
            if not include and not exclude:
                break
            chosen = chosen | include
            omitted = omitted | exclude
        selected = tuple(sorted(chosen))
        if unknown and prune is not None and prune(selected, tuple(sorted(unknown))):
            return
        if not unknown:
            yield selected
            return
        i = min(unknown)
        # Rank-neutral choices may still be necessary for feasibility, but
        # explore omission first so they do not inflate the first incumbent.
        if prefer_include is not None and prefer_include(selected, i):
            yield from visit(chosen | {i}, omitted)
            yield from visit(chosen, omitted | {i})
        else:
            yield from visit(chosen, omitted | {i})
            yield from visit(chosen | {i}, omitted)

    yield from visit(frozenset(), initial_omitted)


def _logic_verification_selections(
    size: int, clauses: list[tuple[int, ...]], conflicts: list[tuple[int, int]],
    capacities: list[int], minimum_usage: list[int], usage: list[list[int]], node_limit: int,
    *, prune: Callable[[tuple[int, ...], tuple[int, ...]], bool] | None = None,
    omitted_mask: int = 0,
) -> Iterator[tuple[int, ...]]:
    """Reverse bitmask search, rejecting impossible tentative assignments."""
    masks = [(sum(1 << (lit - 1) for lit in clause if lit > 0),
              sum(1 << (-lit - 1) for lit in clause if lit < 0)) for clause in clauses]
    conflict_masks = [(1 << a) | (1 << b) for a, b in conflicts]
    full = (1 << size) - 1
    nodes = 0

    def feasible(chosen: int, omitted: int) -> bool:
        if any((positive & omitted) == positive and (negative & chosen) == negative
               for positive, negative in masks):
            return False
        if any(chosen & pair == pair for pair in conflict_masks):
            return False
        return all(sum(usage[i][j] for i in range(size) if chosen & (1 << i)) <= cap
                   and sum(usage[i][j] for i in range(size) if not omitted & (1 << i))
                   >= minimum_usage[j] for j, cap in enumerate(capacities))

    def visit(chosen: int, omitted: int) -> Iterator[tuple[int, ...]]:
        nonlocal nodes
        nodes += 1
        if nodes > node_limit:
            raise RankSearchLimitError("logic rank verification node limit exceeded")
        if not feasible(chosen, omitted):
            return
        while True:
            undecided = full & ~(chosen | omitted)
            changed = False
            for i in range(size - 1, -1, -1):
                bit = 1 << i
                if not undecided & bit:
                    continue
                can_include = feasible(chosen | bit, omitted)
                can_exclude = feasible(chosen, omitted | bit)
                if not can_include and not can_exclude:
                    return
                if not can_include:
                    omitted |= bit
                    changed = True
                elif not can_exclude:
                    chosen |= bit
                    changed = True
            if not changed:
                break
        selected = tuple(i for i in range(size) if chosen & (1 << i))
        if not undecided:
            yield selected
            return
        if prune is not None:
            available = tuple(i for i in range(size) if undecided & (1 << i))
            if prune(selected, available):
                return
        bit = 1 << (undecided.bit_length() - 1)
        if prune is not None:
            # Try the lower-cardinality branch first when there is an objective.
            yield from visit(chosen, omitted | bit)
            yield from visit(chosen | bit, omitted)
        else:
            yield from visit(chosen | bit, omitted)
            yield from visit(chosen, omitted | bit)

    yield from visit(0, omitted_mask)


def plan_logic_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], *, clauses: list[tuple[int, ...]], minimum_usage: list[int],
    setup_groups: list[tuple[int, ...]], setup_costs: list[int],
    conflicts: list[tuple[int, int]], capacities: list[int], usage: list[list[int]],
    budget: int | None = None, node_limit: int = MAX_RESOURCE_SEARCH_NODES,
) -> RankExtensionPlan:
    """Experimental exact CNF selection, not execution ordering or scheduling.

    Signed literal +/-k selects or excludes zero-based candidate k-1.
    All clauses must hold, with at least one literal true in each clause.
    Achievable rank ignores budget; the plan maximizes affordable rank then
    minimizes cost, cardinality and sorted indices. Infeasibility and search
    exhaustion raise distinct exceptions, rather than returning an invalid plan.
    """
    base, rows, excluded = _resource_problem(
        design, candidates, costs, setup_groups, setup_costs, conflicts,
        capacities, usage, budget, node_limit,
    )
    _checked_logic_constraints(len(rows), clauses, minimum_usage, capacities)
    basis: dict[int, list[Fraction]] = {}
    for row in base:
        extended = _extend_projected_basis(row, basis)
        if extended is not None:
            basis = extended
    original = len(basis)
    achievable = original
    best: tuple[int, int, int, tuple[int, ...]] | None = None

    def score_cost(selected: tuple[int, ...]) -> int:
        cost = 0
        active: set[int] = set()
        for i in selected:
            cost += costs[i] + sum(setup_costs[g] for g in setup_groups[i] if g not in active)
            active.update(setup_groups[i])
        return cost

    def prune(selected: tuple[int, ...], available: tuple[int, ...]) -> bool:
        # Unconstrained rank must include unaffordable branches. The separate
        # affordable bound ignores every row that cannot be added even by itself.
        selected_basis = basis
        for i in selected:
            extended = _extend_projected_basis(rows[i], selected_basis)
            if extended is not None:
                selected_basis = extended
        upper_basis = selected_basis
        for i in available:
            extended = _extend_projected_basis(rows[i], upper_basis)
            if extended is not None:
                upper_basis = extended
        if len(upper_basis) > achievable:
            return False
        cost = score_cost(selected)
        if budget is not None and cost > budget:
            return True
        if best is None:
            return False

        affordable = tuple(i for i in available if budget is None or costs[i] <= budget - cost)
        if len(affordable) == len(available):
            upper = len(upper_basis)
        else:
            affordable_basis = selected_basis
            for i in affordable:
                extended = _extend_projected_basis(rows[i], affordable_basis)
                if extended is not None:
                    affordable_basis = extended
            upper = len(affordable_basis)

        cheapest = sorted(costs[i] for i in affordable)
        if budget is not None:
            # At least one row is needed per rank gain. Relax all future setup
            # charges and spend the remaining budget on the cheapest rows.
            prefix_spend = tuple(accumulate(cheapest))
            upper = min(upper, len(selected_basis) + sum(v <= budget - cost for v in prefix_spend))
        if upper != -best[0]:
            return upper < -best[0]
        needed = max(0, upper - len(selected_basis))
        lowest_cost = cost + sum(cheapest[:needed])
        earliest = tuple(sorted((*selected, *affordable[:needed])))
        return (-upper, lowest_cost, len(selected) + needed, earliest) >= best

    def prefer_include(selected: tuple[int, ...], i: int) -> bool:
        current = basis
        for j in selected:
            extended = _extend_projected_basis(rows[j], current)
            if extended is not None:
                current = extended
        return _extend_projected_basis(rows[i], current) is not None

    # Neutral exact duplicates preserve CNF, conflicts and resource usage;
    # identical setup sets preserve activation when replacing or dropping one.
    incident = {abs(literal) - 1 for clause in clauses for literal in clause}
    incident.update(i for edge in conflicts for i in edge)
    seen: set[tuple[tuple[Fraction, ...], frozenset[int], tuple[int, ...]]] = set()
    dominated: set[int] = set()
    for i in sorted(range(len(rows)), key=lambda j: (costs[j], j)):
        if i in incident or any(
            used and floor for used, floor in zip(usage[i], minimum_usage, strict=True)
        ):
            continue
        key = (tuple(rows[i]), frozenset(setup_groups[i]), tuple(usage[i]))
        if key in seen:
            dominated.add(i)
        else:
            seen.add(key)
    for selected in _logic_selections(len(rows), clauses, excluded, capacities,
                                      minimum_usage, usage, node_limit, prune=prune,
                                      prefer_include=prefer_include, initial_omitted=frozenset(dominated)):
        current = basis
        for i in selected:
            extended = _extend_projected_basis(rows[i], current)
            if extended is not None:
                current = extended
        rank = len(current)
        achievable = max(achievable, rank)
        cost = score_cost(selected)
        score = (-rank, cost, len(selected), selected)
        if (budget is None or cost <= budget) and (best is None or score < best):
            best = score
    if best is None:
        raise RankConstraintInfeasibleError("no feasible selection within stated budget")
    return RankExtensionPlan(original, achievable, -best[0], best[3], best[1], len(base[0]))


def verify_logic_rank_extension(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], plan: RankExtensionPlan, *, clauses: list[tuple[int, ...]],
    minimum_usage: list[int], setup_groups: list[tuple[int, ...]], setup_costs: list[int],
    conflicts: list[tuple[int, int]], capacities: list[int], usage: list[list[int]],
    budget: int | None = None, node_limit: int = MAX_RESOURCE_SEARCH_NODES,
) -> bool:
    """Independently verify exact optimum; exhaustion raises, not certifies."""
    try:
        base, rows, _ = _resource_problem(
            design, candidates, costs, setup_groups, setup_costs, conflicts,
            capacities, usage, budget, node_limit,
        )
        _checked_logic_constraints(len(rows), clauses, minimum_usage, capacities)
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
    best: tuple[int, int, int, tuple[int, ...]] | None = None
    achievable = original

    def prune(selected: tuple[int, ...], available: tuple[int, ...]) -> bool:
        # Work from integer ranks over the original rows, independent of the
        # planner's row-reduction updates and the submitted certificate.
        mandatory_rows = [*base, *(rows[i] for i in selected)]
        relaxed_rank = _integer_rank([*mandatory_rows, *(rows[i] for i in available)], columns)
        if relaxed_rank > achievable:
            return False
        active_groups = {g for i in selected for g in setup_groups[i]}
        cost_floor = sum(costs[i] for i in selected) + sum(setup_costs[g] for g in active_groups)
        if budget is not None and cost_floor > budget:
            return True
        if best is None:
            return False
        target = -best[0]
        if relaxed_rank < target:
            return True

        committed_rank = _integer_rank(mandatory_rows, columns)
        eligible = available
        if budget is not None:
            remainder = budget - cost_floor
            eligible = tuple(i for i in available if costs[i] <= remainder)
            if len(eligible) != len(available):
                relaxed_rank = _integer_rank(
                    [*mandatory_rows, *(rows[i] for i in eligible)], columns,
                )
        gain_costs = sorted(costs[i] for i in eligible)
        if budget is not None:
            spend = cost_floor
            max_buys = 0
            for marginal in gain_costs:
                spend += marginal
                if spend > budget:
                    break
                max_buys += 1
            relaxed_rank = min(relaxed_rank, committed_rank + max_buys)
        if relaxed_rank != target:
            return relaxed_rank < target
        need = max(0, target - committed_rank)
        cost_floor += sum(gain_costs[:need])
        if cost_floor != best[1]:
            return cost_floor > best[1]
        count_floor = len(selected) + need
        if count_floor != best[2]:
            return count_floor > best[2]
        return tuple(sorted((*selected, *eligible[:need]))) >= best[3]

    # Independently test each pair of original rows, including eligibility.
    neutral = [
        i for i in range(len(rows))
        if all(
            used == 0 or floor == 0
            for used, floor in zip(usage[i], minimum_usage, strict=True)
        )
        and all(abs(literal) != i + 1 for clause in clauses for literal in clause)
        and all(i not in edge for edge in conflicts)
    ]
    omitted_mask = 0
    for i in neutral:
        if any(rows[j] == rows[i] and (costs[j], j) < (costs[i], i)
               and usage[j] == usage[i] and set(setup_groups[j]) == set(setup_groups[i]) for j in neutral):
            omitted_mask |= 1 << i
    for selected in _logic_verification_selections(len(rows), clauses, conflicts, capacities,
                                                   minimum_usage, usage, node_limit, prune=prune, omitted_mask=omitted_mask):
        groups = {g for i in selected for g in setup_groups[i]}
        cost = sum(costs[i] for i in selected) + sum(setup_costs[g] for g in groups)
        rank = _integer_rank([*base, *(rows[i] for i in selected)], columns)
        achievable = max(achievable, rank)
        score = (-rank, cost, len(selected), selected)
        if (budget is None or cost <= budget) and (best is None or score < best):
            best = score
    if best is None:
        return False
    return plan == RankExtensionPlan(original, achievable, -best[0], best[3], best[1], columns)


MAX_AOPT_PARAMETERS = 8
MAX_AOPT_COMBINATIONS = 4096


@dataclass(frozen=True)
class NoiseAwarePlan:
    rank_plan: RankExtensionPlan
    expected_squared_parameter_error: Fraction


def _aopt_preflight(n: int, d: int, k: int, limit: int) -> None:
    if type(limit) is not int or not 1 <= limit <= MAX_AOPT_COMBINATIONS:
        raise ValueError("invalid A-optimal combination limit")
    if not 1 <= d <= MAX_AOPT_PARAMETERS:
        raise ValueError("A-optimal prototype supports one to eight parameters")
    if comb(n, k) > limit:
        raise RankSearchLimitError("A-optimal tie class preflight exceeds limit")


def _aopt_determinant(matrix: list[list[Fraction]]) -> Fraction:
    a = [list(row) for row in matrix]
    determinant = Fraction(1)
    for k in range(len(a)):
        pivot = next((i for i in range(k, len(a)) if a[i][k]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != k:
            a[pivot], a[k] = a[k], a[pivot]
            determinant = -determinant
        leading = a[k][k]
        determinant *= leading
        for i in range(k+1,len(a)):
            factor = a[i][k] / leading
            for j in range(k+1,len(a)):
                a[i][j] -= factor*a[k][j]
    return determinant


def _aopt_cofactors(rows: list[list[int | Fraction]], columns: int) -> Fraction | None:
    gram = [[sum((Fraction(row[i])*Fraction(row[j]) for row in rows), Fraction(0))
             for j in range(columns)] for i in range(columns)]
    den = _aopt_determinant(gram)
    if not den:
        return None
    return sum((_aopt_determinant([[gram[i][j] for j in range(columns) if j!=k]
                                  for i in range(columns) if i!=k])
                for k in range(columns)), Fraction(0))/den


def _aopt_independent_inverse(rows: list[list[int | Fraction]], columns: int) -> Fraction | None:
    matrix = [[Fraction(int(j == i+columns)) for j in range(2*columns)] for i in range(columns)]
    for row in rows:
        for i in range(columns):
            for j in range(columns):
                matrix[i][j] += Fraction(row[i])*Fraction(row[j])
    for k in range(columns):
        pivot = next((i for i in range(k,columns) if matrix[i][k]),None)
        if pivot is None:
            return None
        matrix[k],matrix[pivot] = matrix[pivot],matrix[k]
        lead = matrix[k][k]
        matrix[k] = [v/lead for v in matrix[k]]
        for i in range(columns):
            if i != k and matrix[i][k]:
                factor = matrix[i][k]
                matrix[i] = [a-factor*b for a,b in zip(matrix[i],matrix[k],strict=True)]
    return sum((matrix[i][columns+i] for i in range(columns)), Fraction(0))


def plan_rank_extension_aoptimal(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], *, budget: int | None = None,
    combination_limit: int = MAX_AOPT_COMBINATIONS,
) -> NoiseAwarePlan:
    """Break equal full-rank additive-cost/cardinality ties by exact variance.

    Assumes independent unit-variance noise in all base and new observations.
    The units/weights are those of the given linear parameterization. This
    opt-in diagnostic does not change rank selection, scheduling or science
    defaults, and is not an optimum for arbitrary constraints or noise.
    """
    primary = plan_rank_extension(design,candidates,costs,budget=budget)
    d = primary.columns
    if primary.planned_rank != d:
        raise RankConstraintInfeasibleError("full rank required for finite A-optimal variance")
    k = d-primary.original_rank
    _aopt_preflight(len(candidates),d,k,combination_limit)
    best = None
    for indices in combinations(range(len(candidates)), k):
        if sum(costs[i] for i in indices) != primary.stated_cost:
            continue
        v = _aopt_cofactors([*design,*(candidates[i] for i in indices)],d)
        if v is not None and (best is None or (v,indices)<best):
            best=(v,indices)
    if best is None:
        raise ArithmeticError("primary optimum has no eligible full-rank tie")
    return NoiseAwarePlan(replace(primary, selected=best[1]),best[0])


def verify_rank_extension_aoptimal(
    design: list[list[int | Fraction]], candidates: list[list[int | Fraction]],
    costs: list[int], result: NoiseAwarePlan, *, budget: int | None = None,
    combination_limit: int = MAX_AOPT_COMBINATIONS,
) -> bool:
    """Verify the original exact rank/cost proof then independently replay ties."""
    if type(result) is not NoiseAwarePlan or type(result.expected_squared_parameter_error) is not Fraction:
        return False
    p=result.rank_plan
    if not verify_rank_extension(design,candidates,costs,p,budget=budget):
        return False
    d=p.columns
    if p.planned_rank!=d or len(p.selected)!=d-p.original_rank:
        return False
    _aopt_preflight(len(candidates),d,len(p.selected),combination_limit)
    wanted=(result.expected_squared_parameter_error,p.selected)
    actual=_aopt_independent_inverse([*design,*(candidates[i] for i in p.selected)],d)
    if actual!=wanted[0]:
        return False
    for indices in combinations(range(len(candidates)),len(p.selected)):
        if sum(costs[i] for i in indices)!=p.stated_cost:
            continue
        v=_aopt_independent_inverse([*design,*(candidates[i] for i in indices)],d)
        if v is not None and (v,indices)<wanted:
            return False
    return True
