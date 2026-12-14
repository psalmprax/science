"""Experimental exact identifiability diagnostic for a fixed linear design.

For noiseless observations y = A theta, indistinguishable parameters differ
by a vector in ker(A). This does not establish practical or nonlinear
identifiability, model validity, causal truth, or scientific promotion.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm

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
        for pivot, witness in sorted(echelon.items()):
            factor = vector[pivot]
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
            for pivot, witness in sorted(basis.items()):
                factor = vector[pivot]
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
