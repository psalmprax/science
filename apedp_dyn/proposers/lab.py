"""Development-only alternatives for the experimental research lab.

Status: experimental
"""

from __future__ import annotations

import ast
import keyword
import math
import re
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase, StrategyArchetype
from apedp_dyn.proposers.composed import PolynomialLibraryProposer, formula_proposal

_RESERVED = {
    "sqrt",
    "exp",
    "log",
    "sin",
    "cos",
    "atan2",
    "Abs",
    "abs",
    "arctan2",
    "numpy",
    "target",
}


def _feature(name: str) -> str:
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", name)
        or "__" in name
        or keyword.iskeyword(name)
        or name in _RESERVED
    ):
        raise ValueError(f"invalid feature name {name!r}")
    return name


def _development(
    train_data: Any, target_col: str | None, inputs: Sequence[str] | None = None
) -> tuple[list[str], np.ndarray, np.ndarray]:
    frame = pd.DataFrame(train_data)
    target = target_col or "target"
    if target not in frame or not frame.columns.is_unique:
        raise ValueError("development data requires a target and unique columns")
    features = [_feature(c) for c in frame if c != target]
    names = features if inputs is None else list(inputs)
    if not set(names).issubset(features):
        raise ValueError("missing feature or target used as a feature")
    selected = frame[[*names, target]]
    for dtype in selected.dtypes:
        if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_complex_dtype(dtype):
            raise ValueError("development data must be real and numeric")
    values = selected.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("development data must be finite")
    return names, values[:, :-1], values[:, -1]


def _proposal(
    proposer_id: str, formula: str, names: list[str], metadata: dict[str, Any]
) -> list[CandidateProposal]:
    return [
        formula_proposal(
            proposer_id, formula, names, metadata, StrategyArchetype.PHYSICAL_INVARIANT
        )
    ]


def _lift(formula: str, edges: dict[str, str], degree: int) -> str:
    """Translate only polynomial arithmetic in the library's synthetic edge names."""
    operators = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}

    def render(node: ast.expr) -> str:
        if isinstance(node, ast.Name) and node.id in edges:
            return edges[node.id]
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (float, int))
            and not isinstance(node.value, bool)
            and math.isfinite(node.value)
        ):
            return repr(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"(-{render(node.operand)})"
        if isinstance(node, ast.BinOp):
            op = operators.get(type(node.op))
            if op is not None:
                return f"({render(node.left)}{op}{render(node.right)})"
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
                exponent = node.right.value
                if type(exponent) is int and 0 <= exponent <= degree:
                    return f"({render(node.left)}**{exponent})"
        raise ValueError("unexpected term from the distance polynomial library")

    return render(ast.parse(formula, mode="eval").body)


class DistancePolynomialProposer(ProposerBase):
    """Fit the existing polynomial search on edge lengths and export coordinate laws."""

    proposer_id = "distance_polynomial"

    def __init__(self, points: Sequence[Sequence[str]]) -> None:
        points = tuple(points)
        if any(isinstance(point, str) for point in points):
            raise ValueError("use a sequence of coordinate names for each point")
        self.points = tuple(tuple(_feature(c) for c in p) for p in points)
        if len(self.points) < 2 or {len(p) for p in self.points} not in ({2}, {3}):
            raise ValueError("supply at least two points of equal dimension, 2 or 3")
        self.columns = [c for p in self.points for c in p]
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("each point coordinate needs a distinct column")

    def fit_and_propose(
        self, train_data: Any, target_col: str | None = None, **kwargs: Any
    ) -> list[CandidateProposal]:
        names, x, y = _development(train_data, target_col, self.columns)
        size = len(self.points)
        edges = math.comb(size, 2)
        # Highest degree up to the library default with residual degrees of freedom.
        degree = next((d for d in (3, 2, 1) if math.comb(edges + d, d) < len(y)), None)
        if degree is None or np.all(y == y[0]):
            return []
        coords = x.reshape(len(y), size, -1)
        lengths, expressions = {}, {}
        for i, j in combinations(range(size), 2):
            key = f"d{i}_{j}"
            lengths[key] = np.linalg.norm(coords[:, i] - coords[:, j], axis=1)
            terms = (f"({a}-{b})**2" for a, b in zip(self.points[i], self.points[j], strict=True))
            expressions[key] = "sqrt(" + "+".join(terms) + ")"
        frame = pd.DataFrame(lengths).assign(target=y)
        proposals = PolynomialLibraryProposer(degree=degree).fit_and_propose(frame)
        if not proposals:
            return []
        (polynomial,) = proposals
        metadata = {
            **polynomial.metadata,
            "degree": degree,
            "selection_pool_size": math.comb(edges + degree, degree),
        }
        return _proposal(
            self.proposer_id, _lift(polynomial.formula, expressions, degree), names, metadata
        )


class NumericProposer(ProposerBase):
    """Affine least squares on centered, scaled development columns."""

    proposer_id = "numeric_affine"

    def fit_and_propose(
        self, train_data: Any, target_col: str | None = None, **kwargs: Any
    ) -> list[CandidateProposal]:
        names, x, y = _development(train_data, target_col)
        if not names or len(y) < 2 or np.all(y == y[0]):
            return []
        varying = (x != x[0]).any(axis=0)
        if not varying.any():
            return []
        x = x[:, varying]
        center = x.mean(axis=0)
        scale = np.max(np.abs(x - center), axis=0)
        target = y - y.mean()
        slopes, _, rank, _ = np.linalg.lstsq((x - center) / scale, target, rcond=None)
        slopes /= scale
        intercept = float(y.mean() - center @ slopes)
        if not np.isfinite(slopes).all() or not math.isfinite(intercept):
            raise ValueError("nonfinite affine fit")
        if np.linalg.norm(target - (x - center) @ slopes) >= np.linalg.norm(target):
            return []
        inputs = [name for name, keep in zip(names, varying, strict=True) if keep]
        terms = [f"({float(w)!r})*{name}" for w, name in zip(slopes, inputs, strict=True) if w]
        formula = " + ".join([repr(intercept), *terms])
        return _proposal(
            self.proposer_id, formula, inputs, {"rank": int(rank), "selection_pool_size": 1}
        )


class InterventionProposer(ProposerBase):
    """A two-arm randomized experiment explicitly declared by the caller.

    Construction asserts randomized assignment. A binary observational field
    alone cannot justify this model. The uncertainty assumes independent units.
    """

    proposer_id = "randomized_intervention"

    def __init__(self, treatment: str) -> None:
        self.treatment = _feature(treatment)

    def fit_and_propose(
        self, train_data: Any, target_col: str | None = None, **kwargs: Any
    ) -> list[CandidateProposal]:
        names, x, y = _development(train_data, target_col, [self.treatment])
        assignment = x[:, 0]
        if not np.isin(assignment, [0.0, 1.0]).all():
            raise ValueError("randomized treatment must use 0 and 1")
        control, treated = y[assignment == 0], y[assignment == 1]
        if min(len(control), len(treated)) < 2:
            raise ValueError("sample variance requires at least two observations per arm")
        baseline = float(control.mean())
        effect = float(treated.mean()) - baseline
        se = math.hypot(
            *(float(arm.std(ddof=1)) / math.sqrt(len(arm)) for arm in (control, treated))
        )
        if not all(map(math.isfinite, (baseline, effect, se))):
            raise ValueError("nonfinite intervention estimate")
        metadata = {
            "design": "caller_declared_randomized",
            "treatment": self.treatment,
            "average_treatment_effect": effect,
            "standard_error": se,
            "n_control": len(control),
            "n_treated": len(treated),
            "selection_pool_size": 1,
        }
        formula = f"{baseline!r} + ({effect!r})*{self.treatment}"
        return _proposal(self.proposer_id, formula, names, metadata)
