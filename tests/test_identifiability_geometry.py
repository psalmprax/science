from fractions import Fraction
from random import Random

import pytest

from apedp_dyn.discovery_l2.identifiability_geometry import analyze_linear_identifiability


def check_kernel(design, result):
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
