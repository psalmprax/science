"""The second trap generator (apedp_dyn/recursion/trap_laws_2.py): laws aimed at the mode that asks for measurements."""
from __future__ import annotations

import numpy as np
import sympy as sp

from apedp_dyn.discovery_l2 import wider_rows
from apedp_dyn.recursion import curriculum, trap_laws, trap_laws_2


def _law(problem: curriculum.Problem):  # type: ignore[no-untyped-def]
    function = sp.lambdify([sp.Symbol(n) for n in problem.names], problem.truth, "numpy")
    return lambda X: function(*X.T)


def test_a_key_gives_one_law_everywhere_and_every_family_is_drawn() -> None:
    batch = trap_laws_2.batch(120, "a test")
    assert [p.text for p in batch] == [p.text for p in trap_laws_2.batch(120, "a test")]
    assert [p.text for p in batch] != [p.text for p in trap_laws_2.batch(120, "another test")]
    assert {trap_laws_2.draw(p.key)[2] for p in batch} == set(trap_laws_2.FAMILIES)
    assert {p.inputs for p in batch} == {1, 2} and {p.noise for p in batch} == {0.01} and {p.level for p in batch} == {-1}
    assert [p.noise for p in trap_laws_2.batch(4, "a test", (0.0, 0.01))] == [0.0, 0.01, 0.0, 0.01]


def test_every_law_has_a_value_and_varies_on_its_table() -> None:
    for problem in trap_laws_2.batch(60, "a test"):
        rows = problem.rows()
        assert np.all(np.isfinite(rows["y"])) and float(np.std(rows["y"])) > 0, problem.text


def test_the_families_are_not_the_first_generator_s_and_use_no_function_kept_for_a_blind_arm() -> None:
    assert not set(trap_laws_2.FAMILIES) & set(trap_laws.FAMILIES)
    for problem in trap_laws_2.batch(120, "a test"):
        assert not any(name in problem.text for name in ("tanh", "erf", "atan", "sinh", "Abs", "Max", "Min")), problem.text


def test_each_family_does_what_it_is_aimed_at() -> None:
    by_family: dict[str, list[curriculum.Problem]] = {}
    for problem in trap_laws_2.batch(240, "a test"):
        by_family.setdefault(trap_laws_2.draw(problem.key)[2], []).append(problem)
    low, high = wider_rows.wide_range(curriculum.LOW, curriculum.HIGH)
    for problem in by_family["difference"]:              # nothing to see on the diagonal
        assert problem.inputs == 2
        assert np.allclose(_law(problem)(np.array([[low, low], [high, high], [3.0, 3.0]])), 0.0)
    for problem in by_family["inner edge"]:              # no value just above the wider range's lower end
        at = np.full((1, problem.inputs), low + 0.05)
        assert not np.isfinite(wider_rows.real_values(_law(problem), at))[0], problem.text
    for problem in by_family["inner pole"]:              # the pole lies between the wider range's lower end and the table
        if problem.inputs == 1:
            below, above = _law(problem)(np.array([[low + 0.01], [curriculum.LOW]]))
            assert below < 0 < above, problem.text
    for problem in by_family["knee"]:                    # nearer a straight line on the table than beyond it
        if problem.inputs == 1:
            law = _law(problem)
            slope = (law(np.array([[5.0]])) - law(np.array([[1.0]]))) / 4.0
            assert law(np.array([[high]]))[0] < law(np.array([[5.0]]))[0] + slope[0] * (high - 5.0)
