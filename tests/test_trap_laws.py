"""The red-team generator of the wrong-report loop (apedp_dyn/recursion/trap_laws.py): another generator than the
curriculum, whose laws turn just beyond the table."""
from __future__ import annotations

import numpy as np
import sympy as sp

from apedp_dyn.discovery_l2 import wider_rows
from apedp_dyn.recursion import curriculum, trap_laws


def test_a_key_gives_the_same_law_and_every_table_is_finite() -> None:
    first, again = trap_laws.batch(40, "test"), trap_laws.batch(40, "test")
    assert [p.text for p in first] == [p.text for p in again]
    assert {p.inputs for p in first} == {1, 2} and {p.noise for p in first} == {0.0, 0.01}
    for problem in first:
        rows = problem.rows()
        assert np.all(np.isfinite(rows["y"])) and np.all(np.isfinite(rows["test_clean"])), problem.text


def test_its_laws_are_not_the_curriculum_s() -> None:
    drawn = {curriculum.structure(p.truth) for p in curriculum.Curriculum(1).batch(200, "test")}
    assert not drawn & {curriculum.structure(p.truth) for p in trap_laws.batch(200, "test")}


def test_on_most_tables_the_lowest_polynomial_that_fits_the_table_fails_on_the_range_twice_as_wide() -> None:
    rng, fooled, fitted = np.random.default_rng(5), 0, 0
    for family in trap_laws.FAMILIES:
        for _ in range(10):
            f = sp.lambdify(sp.Symbol("x0"), sp.sympify(trap_laws._one(family, rng, "x0")), "numpy")
            x = rng.uniform(curriculum.LOW, curriculum.HIGH, 700)
            y = np.asarray(f(x), dtype=float)
            fits = [c for c in (np.polyfit(x, y, degree) for degree in (2, 3, 4))
                    if 1 - np.mean((np.polyval(c, x) - y) ** 2) / np.var(y) >= 0.9999]
            if not fits:
                continue
            coefficients = fits[0]                                       # the lowest degree that fits the table
            fitted += 1
            W = wider_rows.wide_rows([(curriculum.LOW, curriculum.HIGH)], lambda X, f=f: np.asarray(f(X[:, 0]), dtype=float), seed=1)
            r2 = wider_rows.r_squared(np.asarray(f(W[:, 0]), dtype=float), np.polyval(coefficients, W[:, 0]))
            fooled += r2 is None or r2 < 0.999
    assert fitted >= 30 and fooled >= 0.75 * fitted
