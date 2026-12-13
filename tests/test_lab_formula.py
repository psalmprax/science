"""Audit-only tests of the real formula language."""

import numpy as np
import pandas as pd
import pytest

from apedp_dyn.lab.formula import evaluate, rename, validate_names
from apedp_dyn.proposers.composed import PolynomialLibraryProposer
from apedp_dyn.proposers.geometric import GeometricLawProposer


def test_arithmetic_constants_and_renaming():
    frame = pd.DataFrame({"x": [1, 4, 9], "mass_2": [2, 1, -1]})
    expr = "sqrt(x) + Abs(mass_2) - 1.0e-8 + x**(-1/2)"
    new = rename(expr, {"x": "radius", "mass_2": "m"})
    assert new == "sqrt(radius) + Abs(m) - 1.0e-8 + radius**(-1/2)"
    result = evaluate(expr, frame)
    np.testing.assert_allclose(result, [4, 3.5, 4 + 1 / 3] - np.full(3, 1e-8))
    np.testing.assert_allclose(
        result, evaluate(new, frame.rename(columns={"x": "radius", "mass_2": "m"}))
    )
    np.testing.assert_array_equal(evaluate("3/2", frame), [1.5] * 3)
    np.testing.assert_array_equal(evaluate("-1", pd.DataFrame(index=[1, 2])), [-1.0, -1.0])
    assert rename("atan2(x, x1) + xx", {"x": "x1", "x1": "x"}) == "atan2(x1, x) + xx"


def test_special_functions():
    x = np.array([0.1, 0.5, 1.0, 2.0])
    formula = "sin(x)+cos(x)+log(exp(x))+atan2(-x, x)+x**-2"
    expected = np.sin(x) + np.cos(x) + x - np.pi / 4 + x**-2
    np.testing.assert_allclose(evaluate(formula, pd.DataFrame({"x": x})), expected)


@pytest.mark.parametrize(
    "names",
    [
        [],
        ["x", "x"],
        ["x", "bad__name"],
        ["__a"],
        ["2a"],
        ["lambda"],
        ["x.y"],
        ["ν"],
        ["target"],
        ["abs"],
        ["sqrt"],
        ["atan2"],
        ["numpy"],
        ["arctan2"],
        ["sin"],
        ["cos"],
        ["log"],
        ["exp"],
        ["Abs"],
        [""],
        [4],
    ],
)
def test_bad_variable_names(names):
    with pytest.raises(ValueError):
        validate_names(names)


@pytest.mark.parametrize(
    "expr",
    [
        "x.real",
        "x.__class__",
        "x.reshape(1)",
        "np.sqrt(x)",
        "__import__('os')",
        "1j",
        "x > 0",
        "True",
        "0 if x else 1",
        "x and x",
        "x[0]",
        "1//3",
        "x ^ 2",
        "x % 3",
        "x ** 65",
        "x**x",
        "x**(x+2)",
        "x**(1/0)",
        "x**(1/1e-30)",
        "x**(1e500)",
        "abs(x)",
        "sin()",
        "sin(x,x)",
        "atan2(x)",
        "log(x,2)",
        "foo(x)",
        "exp(x=x)",
        "x#ignore",
        "x+",
        "x+" * 500 + "x",
        "x\\n+y",
        "1e500",
    ],
)
def test_invalid_expressions_fail_both_paths(expr):
    with pytest.raises(ValueError):
        evaluate(expr, pd.DataFrame({"x": [1.0]}))
    with pytest.raises(ValueError):
        rename(expr, {"x": "z"})


@pytest.mark.parametrize(
    "expr", ["1/0", "1/x", "sqrt(-1)", "log(x)", "exp(1e250)", "atan2(x,x)", "missing"]
)
def test_real_domain_and_missing_columns(expr):
    with pytest.raises(ValueError):
        evaluate(expr, pd.DataFrame({"x": [0.0, 1.0]}))


@pytest.mark.parametrize(
    "mapping", [{"x": "y"}, {"z": "sin"}, {"x": "a()", "y": "b"}, {"x": "a", "y": "a"}]
)
def test_invalid_or_colliding_mapping(mapping):
    with pytest.raises(ValueError):
        rename("x+y", mapping)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1j, True, None, "3"])
def test_bad_features_rejected_even_for_constants(bad):
    with pytest.raises(ValueError):
        evaluate("1", pd.DataFrame({"x": [bad]}))


def test_masked_and_duplicate_features():
    with pytest.raises(ValueError):
        evaluate("x", pd.DataFrame({"x": np.ma.array([1.0, 2.0], mask=[True, False])}))
    with pytest.raises(ValueError):
        evaluate("x", pd.DataFrame([[1, 2]], columns=["x", "x"]))


def test_polynomial_round_trip():
    x = np.linspace(-2, 2, 70)
    features = pd.DataFrame({"x": x})
    (p,) = PolynomialLibraryProposer().fit_and_propose(features.assign(target=1 + 3 * x - x**3))
    np.testing.assert_allclose(evaluate(p.formula, features), p.compute_score(features))


@pytest.mark.parametrize(
    "kind", ["signed_volume", "normalized", "dihedral", "log_stretch", "solid"]
)
def test_geometry_round_trip(kind):
    points = tuple(tuple(f"p{i}{axis}" for axis in "xyz") for i in range(4))
    rng = np.random.default_rng(9541)
    data = rng.normal(size=(144, 4, 3))
    u, v, w = (data[:, i] - data[:, 0] for i in range(1, 4))

    def dot(a, b):
        return np.sum(a * b, axis=1)

    def norm(a):
        return np.linalg.norm(a, axis=1)

    triple = dot(np.cross(u, v), w)
    product = norm(u) * norm(v) * norm(w)
    n, m = np.cross(u, v), np.cross(u, w)
    target = {
        "signed_volume": triple / 6,
        "normalized": triple / product,
        "dihedral": dot(n, m) / (norm(n) * norm(m)),
        "log_stretch": np.log(norm(u) / norm(w)),
        "solid": 2
        * np.arctan2(
            triple, product + dot(u, v) * norm(w) + dot(u, w) * norm(v) + dot(v, w) * norm(u)
        ),
    }[kind]
    features = pd.DataFrame(data.reshape(len(data), -1), columns=[c for p in points for c in p])
    stage = GeometricLawProposer(points, oriented=True)
    (p,) = stage.fit_and_propose(features.assign(target=target))
    new_frame = features * 2.7 + 4
    np.testing.assert_allclose(evaluate(p.formula, new_frame), p.compute_score(new_frame))
    np.testing.assert_allclose(evaluate(p.formula, features), target)
