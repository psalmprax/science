"""The proposer of laws from a linear differential equation the target satisfies (experimental, not in force)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sympy as sp
from numpy.polynomial import Polynomial

from apedp_dyn.grammar.proposer_interface import CandidateProposal
from apedp_dyn.proposers import differential_form as df

ROWS = 200


def _table(law: str, lo: float, hi: float, noise: float = 0.0, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng([seed, round(noise * 1e4)])
    x = np.sort(rng.uniform(lo, hi, ROWS))
    clean = np.asarray(sp.lambdify(sp.Symbol("x"), sp.sympify(law), "numpy")(x), dtype=float) * np.ones(ROWS)
    y = clean + noise * float(np.std(clean)) * rng.standard_normal(ROWS)
    return pd.DataFrame({"x": x, "target": y}), clean


def _r2_wide(formula: str, law: str, lo: float, hi: float) -> float:
    """The proposal against the law on rows from twice the range, beyond the table."""
    x = sp.Symbol("x")
    wide = np.linspace(lo, lo + 2 * (hi - lo), 400)
    want = np.asarray(sp.lambdify(x, sp.sympify(law), "numpy")(wide), dtype=float) * np.ones(len(wide))
    got = np.asarray(sp.lambdify(x, sp.sympify(formula, locals={"x": x}), "numpy")(wide), dtype=float) * np.ones(len(wide))
    return float(1 - np.sum((want - got) ** 2) / np.sum((want - want.mean()) ** 2))


@pytest.mark.parametrize(("law", "lo", "hi"), [
    ("2.5*x**1.7", 0.5, 4.0),                       # equidimensional
    ("3*exp(-0.8*x) + 1.5", 0.0, 4.0),              # constant coefficients, a zero root
    ("1.2*exp(-0.3*x)*cos(2*x)", 0.0, 6.0),          # constant coefficients, complex roots
    ("2*x/(0.8 + x)", 0.1, 6.0),                    # first order, by partial fractions
    ("0.5*x**2 - 1.2*x + 0.3", -2.0, 3.0),          # polynomial
])
def test_precise_rows_give_the_law_first_and_flag_it_exact(law: str, lo: float, hi: float) -> None:
    frame, _clean = _table(law, lo, hi)
    proposer = df.DifferentialFormProposer()
    found = list(proposer.fit_and_propose(frame, "target"))
    assert found and all(isinstance(p, CandidateProposal) for p in found)
    first = found[0]
    assert first.metadata["exact"] is True
    assert _r2_wide(first.formula, law, lo, hi) > 1 - 1e-6     # the law's own form: it holds beyond the table


def test_a_law_without_a_short_linear_equation_is_never_flagged_exact() -> None:
    frame, _clean = _table("2/(1 + exp(-1.5*(x - 1)))", -2.0, 4.0)   # logistic: not holonomic
    found = list(df.DifferentialFormProposer().fit_and_propose(frame, "target"))
    assert not any(p.metadata["exact"] for p in found)


def test_noisy_rows_still_propose_but_rarely_exact() -> None:
    frame, _clean = _table("2.5*x**1.7", 0.5, 4.0, noise=0.05)
    found = list(df.DifferentialFormProposer().fit_and_propose(frame, "target"))
    assert found                                              # ranked proposals, best first
    bics = [p.metadata["bic"] for p in found]
    assert bics == sorted(bics)


def test_refuses_more_than_one_input_and_too_few_rows() -> None:
    proposer = df.DifferentialFormProposer()
    two = pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0), "target": np.arange(50.0)})
    assert proposer.fit_and_propose(two, "target") == []
    assert "one input" in proposer.last_run["why_not"]
    few = pd.DataFrame({"x": np.arange(1.0, 10.0), "target": np.arange(1.0, 10.0) ** 2})
    assert proposer.fit_and_propose(few, "target") == []
    assert "rows" in proposer.last_run["why_not"]


def test_noise_level_reads_the_noise_of_a_smooth_curve() -> None:
    rng = np.random.default_rng(1)
    u = np.sort(rng.uniform(0, 3, 400))
    Y = np.sin(u) + 0.01 * rng.standard_normal(400)
    assert 0.007 < df.noise_level(u, Y) < 0.013


def test_first_order_solution_by_partial_fractions() -> None:
    u = sp.Symbol("u")
    # (0.8 + u) * u * y' - 0.8 * y = 0 has the solution u / (0.8 + u)
    p1 = Polynomial([0.0, 0.8, 1.0])
    p0 = Polynomial([-0.8])
    solution = df.first_order_solution(p0, p1, u)
    assert solution is not None
    ratio = sp.lambdify(u, solution / (u / (0.8 + u)), "numpy")(np.array([0.3, 1.0, 4.0]))
    assert np.allclose(ratio, ratio[0], rtol=1e-6)


def test_the_proposer_decides_nothing() -> None:
    frame, _clean = _table("2.5*x**1.7", 0.5, 4.0)
    found = df.DifferentialFormProposer().fit_and_propose(frame, "target")
    for p in found:
        assert not hasattr(p, "accepted") and "accepted" not in p.metadata


# Found by red-teaming the proposer before its first push (9 December 2026).

def test_rows_that_are_mostly_noise_are_never_exact() -> None:
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0.5, 4.0, ROWS))
    for y in (rng.normal(size=ROWS), np.sin(1000 * x)):         # pure noise; a sine sampled far too sparsely
        found = df.DifferentialFormProposer().fit_and_propose(pd.DataFrame({"x": x, "target": y}), "target")
        assert not any(p.metadata["exact"] for p in found)


def test_one_gross_outlier_does_not_make_a_constant_exact() -> None:
    frame, _clean = _table("2.5*x**1.5", 0.5, 4.0)
    frame.loc[77, "target"] = 1e12
    found = df.DifferentialFormProposer().fit_and_propose(frame, "target")
    assert not any(p.metadata["exact"] for p in found)


def test_extreme_tables_give_a_reason_not_an_error() -> None:
    x = np.sort(np.random.default_rng(2).uniform(0.5, 4.0, ROWS))
    proposer = df.DifferentialFormProposer()
    assert proposer.fit_and_propose(pd.DataFrame({"x": x, "target": np.full(ROWS, 3.0)}), "target") == []
    assert "constant" in proposer.last_run["why_not"]
    assert proposer.fit_and_propose(pd.DataFrame({"x": ["a"] * ROWS, "target": ["b"] * ROWS}), "target") == []
    assert "numeric" in proposer.last_run["why_not"]
    assert proposer.fit_and_propose(pd.DataFrame({"x.subs(x, 7)": x, "target": x ** 2}), "target") == []
    assert "plain name" in proposer.last_run["why_not"]
    huge = proposer.fit_and_propose(pd.DataFrame({"x": x, "target": 1e300 * x}), "target")
    assert huge and huge[0].metadata["exact"]                     # no overflow: the law is still read


def test_a_large_table_is_read_from_a_sample_of_its_rows() -> None:
    rng = np.random.default_rng(3)
    x = rng.uniform(0.5, 4.0, 100_000)
    found = df.DifferentialFormProposer().fit_and_propose(pd.DataFrame({"x": x, "target": 2.5 * x ** 1.7}), "target")
    assert found and found[0].metadata["exact"]
    with pytest.raises(ValueError):
        df.weak_form(np.linspace(0, 1, df.MAX_FIT_ROWS + 1), np.zeros(df.MAX_FIT_ROWS + 1))
