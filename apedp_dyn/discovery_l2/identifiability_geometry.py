"""Experimental exact identifiability diagnostic for a fixed linear design.

For noiseless observations y = A theta, indistinguishable parameters differ
by a vector in ker(A). This does not establish practical or nonlinear
identifiability, model validity, causal truth, or scientific promotion.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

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
