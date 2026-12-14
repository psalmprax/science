"""Experimental exact identifiability diagnostic for a fixed linear design.

For noiseless observations y = A theta, indistinguishable parameters differ
by a vector in ker(A). This does not establish practical or nonlinear
identifiability, model validity, causal truth, or scientific promotion.
"""
from dataclasses import dataclass
from fractions import Fraction

MAX_ROWS = 32
MAX_COLUMNS = 16
MAX_ENTRY_BITS = 32


def _bounded_integer(value: int) -> bool:
    return type(value) is int and value.bit_length() <= MAX_ENTRY_BITS


@dataclass(frozen=True)
class LinearIdentifiability:
    rank: int
    columns: int
    pivots: tuple[int, ...]
    nullspace: tuple[tuple[Fraction, ...], ...]

    @property
    def nullity(self) -> int:
        return self.columns - self.rank

    @property
    def identifiable_coordinates(self) -> tuple[bool, ...]:
        """Whether each coordinate is fixed across all equivalent parameters."""
        return tuple(all(vector[j] == 0 for vector in self.nullspace)
                     for j in range(self.columns))

    def identifies_functional(self, coefficients: list[int]) -> bool:
        """Whether a linear functional annihilates every null direction."""
        if (type(coefficients) is not list or len(coefficients) != self.columns
                or not all(_bounded_integer(c) for c in coefficients)):
            raise ValueError("expected bounded integer functional")
        return all(sum((c * v for c, v in zip(coefficients, direction, strict=True)),
                       Fraction(0)) == 0 for direction in self.nullspace)


def analyze_linear_identifiability(design: list[list[int]]) -> LinearIdentifiability:
    """Compute exact rank and a rational nullspace basis by Gauss-Jordan elimination.

    Bounds are engineering limits for caller-supplied development matrices,
    not scientific acceptance thresholds. No data are loaded by this module.
    """
    if type(design) is not list or not 1 <= len(design) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty integer design")
    if type(design[0]) is not list or not 1 <= len(design[0]) <= MAX_COLUMNS:
        raise ValueError("expected bounded nonempty integer design rows")
    columns = len(design[0])
    if any(type(row) is not list or len(row) != columns
           or not all(_bounded_integer(v) for v in row) for row in design):
        raise ValueError("expected rectangular bounded integer design")
    rows = [[Fraction(v) for v in row] for row in design]
    pivots: list[int] = []
    for j in range(columns):
        k = len(pivots)
        pivot = next((i for i in range(k, len(rows)) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[k], rows[pivot] = rows[pivot], rows[k]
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
    return LinearIdentifiability(len(pivots), columns, tuple(pivots), tuple(basis))
