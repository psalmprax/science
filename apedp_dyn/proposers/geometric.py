"""Discover scalar laws from ordered planar or spatial landmarks.

Status: experimental

Use GeometricLawProposer([("ax","ay"), ("bx","by")]) as a search stage.
Only the supplied coordinates and development target enter the search.
"""

from __future__ import annotations

import keyword
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase, StrategyArchetype
from apedp_dyn.proposers.composed import formula_proposal

_Points = tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class _Atom:
    name: str
    expression: sp.Expr
    signed: bool = False


def _pair(a: int, b: int) -> tuple[int, int]:
    """Key of an edge: its two point indices in ascending order, as the length table stores them."""
    return (a, b) if a <= b else (b, a)


def _triple(a: int, b: int, c: int) -> tuple[int, int, int]:
    """Key of a triangle: its three point indices in ascending order, as the area table stores them."""
    first, second, third = sorted((a, b, c))
    return first, second, third


@lru_cache
def _library(points: _Points, oriented: bool) -> tuple[list[_Atom], dict[int, int], Callable[..., Any]]:
    """Compile the same expressions for training and export to the referee."""
    p = [sp.Matrix([sp.Symbol(c, real=True) for c in point]) for point in points]
    atoms: list[_Atom] = []
    partners: dict[int, int] = {}

    def add(name: str, expression: sp.Expr) -> None:
        atoms.append(_Atom(name, expression))

    def determinant(name: str, value: sp.Expr) -> None:
        add(name, sp.Abs(value))
        if oriented:
            i = len(atoms)
            atoms.append(_Atom("signed_" + name, value, True))
            partners[i - 1], partners[i] = i, i - 1

    edges = list(combinations(range(len(p)), 2))
    lengths = {}
    for i, j in edges:
        v = p[j] - p[i]
        square = v.dot(v)
        r = lengths[i, j] = sp.sqrt(square)
        add(f"distance({i},{j})", r)
        add(f"squared_distance({i},{j})", square)
        add(f"inverse_distance({i},{j})", 1 / r)
        add(f"inverse_square({i},{j})", 1 / square)

    for (i, j), (k, last) in combinations(edges, 2):
        a, b = p[j] - p[i], p[last] - p[k]
        if j == k:  # rays from the shared vertex
            a = -a
        r, s = lengths[i, j], lengths[k, last]
        dot = a.dot(b)
        pair = f"({i},{j};{k},{last})"
        add("dot" + pair, dot)
        add("cosine" + pair, dot / (r * s))
        add("product" + pair, r * s)
        add("ratio" + pair, r / s)
        add("log_stretch" + pair, sp.log(r / s))
        add(f"ratio({k},{last};{i},{j})", s / r)
        if len(p[0]) == 2:
            sine_length = sp.Abs(a[0] * b[1] - a[1] * b[0])
        else:
            cross = a.cross(b)
            sine_length = sp.sqrt(cross.dot(cross))
        add("angle" + pair, sp.atan2(sine_length / (r * s), dot / (r * s)))

    # Twice triangle area and six times tetrahedron volume are determinants.
    # Dividing by incident lengths gives a dimensionless shape measurement.
    # Dividing by the opposite face gives a perpendicular distance.
    areas = {}
    for triangle in combinations(range(len(p)), 3):
        i, j, k = triangle
        a, b = p[j] - p[i], p[k] - p[i]
        planar = len(p[0]) == 2
        if planar:
            double = a[0] * b[1] - a[1] * b[0]
        else:
            cross = a.cross(b)
            double = sp.sqrt(cross.dot(cross))
            areas[triangle] = double
        emit = determinant if planar else add
        emit(f"area({i},{j},{k})", double / 2)
        for pos, vertex in enumerate(triangle):
            base = triangle[:pos] + triangle[pos + 1 :]
            # Re-anchor the two ordered rays at this vertex.
            value = -double if planar and pos % 2 else double
            product = math.prod(lengths[_pair(vertex, other)] for other in base)
            label = f"({vertex};{base[0]},{base[1]})"
            emit("sine" + label, value / product)
            emit("line_distance" + label, value / lengths[_pair(base[0], base[1])])

    if len(p[0]) == 3:
        for tetrahedron in combinations(range(len(p)), 4):
            i, j, k, last = tetrahedron
            triple = (p[j] - p[i]).cross(p[k] - p[i]).dot(p[last] - p[i])
            determinant(f"volume({i},{j},{k},{last})", triple / 6)
            for pos, vertex in enumerate(tetrahedron):
                face = tetrahedron[:pos] + tetrahedron[pos + 1 :]
                product = math.prod(lengths[_pair(vertex, other)] for other in face)
                label = f"({vertex};{face[0]},{face[1]},{face[2]})"
                anchored = -triple if pos % 2 else triple
                determinant("normalized_volume" + label, anchored / product)
                determinant("plane_distance" + label, -anchored / areas[_triple(face[0], face[1], face[2])])

                # Solid angle of three rays. Use unit directions so the answer is
                # independent of the distance from the apex to each vertex.
                rays = [(p[q] - p[vertex]) / lengths[_pair(vertex, q)] for q in face]
                denominator = 1 + sum(a.dot(b) for a, b in combinations(rays, 2))
                determinant("solid_angle" + label, 2 * sp.atan2(anchored / product, denominator))

            # For each hinge, compare the two normals taken about the same axis.
            for i, j in combinations(tetrahedron, 2):
                k, last = (v for v in tetrahedron if v not in (i, j))
                axis = p[j] - p[i]
                u, v = p[k] - p[i], p[last] - p[i]
                norm = areas[_triple(i, j, k)] * areas[_triple(i, j, last)]
                label = f"({i},{j};{k},{last})"
                cosine = axis.cross(u).dot(axis.cross(v)) / norm
                sine = lengths[i, j] * axis.dot(u.cross(v)) / norm
                add("dihedral_cosine" + label, cosine)
                determinant("dihedral_angle" + label, sp.atan2(sine, cosine))

    args = [s for point in p for s in point]
    fn = sp.lambdify(args, [a.expression for a in atoms], "numpy", cse=True, docstring_limit=0)
    return atoms, partners, fn


def _sparse_fit(
    table: np.ndarray, y: np.ndarray, max_terms: int, beam_width: int
) -> tuple[list[int], np.ndarray, float, int] | None:
    """Beam search over distinct feature sets, ranked by extended BIC."""
    n = len(y)
    centered = table - table.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    target = y - y.mean()
    scale = np.linalg.norm(target)
    if not (np.isfinite(scale) and scale > 0):
        return None
    # Ignore features constant to arithmetic precision under a change of frame.
    resolution = np.finfo(float).eps * n * np.linalg.norm(table, axis=0)
    valid = np.flatnonzero(np.isfinite(norms) & (norms > resolution))
    m = len(valid)
    X = centered[:, valid] / norms[valid]
    z = target / scale
    scores: dict[tuple[int, ...], float] = {(): 0.0}  # intercept alone

    def penalty(k: int) -> float:
        return k * math.log(n) / 2 + math.log(math.comb(m, k))

    def score(support: tuple[int, ...]) -> float:
        if support not in scores:
            block = X[:, support]
            coeff, _, rank, _ = np.linalg.lstsq(block, z, rcond=None)
            k = len(support)
            loss = np.linalg.norm(block @ coeff - z)
            # Scores below arithmetic resolution represent the same numerical fit.
            residual = max(loss, n * np.finfo(float).eps)
            scores[support] = n * math.log(residual) + penalty(k) if rank == k else math.inf
        return scores[support]

    beam: list[tuple[int, ...]] = [()]
    for _ in range(min(max_terms, m, n - 2)):
        frontier = {tuple(sorted((*base, i))) for base in beam for i in range(m) if i not in base}
        # Break ties in the feature library's order, independent of set iteration.
        beam = sorted(frontier, key=lambda group: (score(group), group))[:beam_width]
        if not beam or not math.isfinite(score(beam[0])):
            break
        k = len(beam[0])
        if score(beam[0]) <= n * math.log(n * np.finfo(float).eps) + penalty(k):
            break
    best = min(scores, key=lambda group: (scores[group], len(group), group))
    if not best:
        return None
    indices = valid[list(best)]
    coeff = np.linalg.lstsq(X[:, best], z, rcond=None)[0] * scale / norms[indices]
    offset = y.mean() - table[:, indices].mean(axis=0) @ coeff
    if not np.isfinite(coeff).all() or not np.isfinite(offset):
        return None
    # An unnecessary intercept can dominate a shrinking length or volume.
    # Compare zero and free intercepts on this support using the same BIC.
    block = table[:, indices]
    scaled = block / norms[indices]
    through_origin = np.linalg.lstsq(scaled, y, rcond=None)[0] / norms[indices]
    floor = scale * n * np.finfo(float).eps
    free_loss = max(np.linalg.norm(block @ coeff + offset - y), floor)
    origin_loss = max(np.linalg.norm(block @ through_origin - y), floor)
    if np.isfinite(origin_loss) and n * math.log(origin_loss / free_loss) <= math.log(n) / 2:
        coeff, offset = through_origin, 0.0
    return indices.tolist(), coeff, offset, len(scores) + 1


class GeometricLawProposer(ProposerBase):
    """Rigid-motion features for scalar targets of small labelled point sets.

    The library grows quartically with landmark count. Each tuple lists the
    coordinate columns of one point, in the same axis order across all points.
    Enable orientation for handedness. max_terms and beam_width limit search work.
    """

    def __init__(
        self,
        points: Sequence[Sequence[str]],
        *,
        oriented: bool = False,
        max_terms: int = 3,
        beam_width: int = 32,
    ):
        if not isinstance(oriented, bool):
            raise ValueError("oriented must be a boolean")
        points = tuple(points)
        if any(isinstance(point, str) for point in points):
            raise ValueError("specify each point as a sequence of coordinate columns")
        self.points = tuple(tuple(point) for point in points)
        if len(self.points) < 2 or {len(p) for p in self.points} not in ({2}, {3}):
            raise ValueError("supply at least two points of the same dimension, 2 or 3")
        self.columns = tuple(c for p in self.points for c in p)
        if len(set(self.columns)) != len(self.columns) or any(
            not isinstance(c, str)
            or not c.isascii()
            or not c.isidentifier()
            or keyword.iskeyword(c)
            or c in {"sqrt", "Abs", "atan2", "numpy", "arctan2", "abs", "log"}
            for c in self.columns
        ):
            raise ValueError("coordinate columns must be distinct, unambiguous identifiers")
        if type(max_terms) is not int or max_terms < 1:
            raise ValueError("max_terms must be a positive integer")
        self.oriented = oriented
        if type(beam_width) is not int or beam_width < 1:
            raise ValueError("beam_width must be a positive integer")
        self.beam_width = beam_width
        self.max_terms = max_terms

    @property
    def proposer_id(self) -> str:
        return "geometric_law"

    def fit_and_propose(
        self, train_data: Any, target_col: str | None = None, **kwargs: Any
    ) -> Sequence[CandidateProposal]:
        frame = pd.DataFrame(train_data)
        target = target_col or "target"
        if target in self.columns or not frame.columns.is_unique:
            raise ValueError("the target and all coordinates must be separate columns")
        raw = frame[[*self.columns, target]].to_numpy()
        if np.iscomplexobj(raw):
            raise ValueError("coordinates and target must be real")
        data = np.asarray(raw, dtype=float)
        if not np.isfinite(data).all():
            raise ValueError("coordinates and target must be finite")
        y = data[:, -1]
        if len(y) < 3 or np.all(y == y[0]):
            return []
        atoms, partners, evaluate = _library(self.points, self.oriented)
        with np.errstate(all="ignore"):
            table = np.column_stack(evaluate(*data[:, :-1].T))
            # Exclude singular and constant features without discarding any rows.
            use = np.isfinite(table).all(axis=0) & (table != table[0]).any(axis=0)
            valid = np.flatnonzero(use)
            fit = _sparse_fit(table[:, valid], y, self.max_terms, self.beam_width)
        if fit is None:
            return []
        support, coeff, offset, tried = fit
        indices = valid[support].tolist()
        configurations = [(indices, coeff)]
        # A development set of one handedness cannot distinguish a signed
        # determinant from its magnitude. Keep both for independent measurement.
        for pos, index in enumerate(indices):
            other = partners.get(index)
            if other is None:
                continue
            signed = table[:, index if atoms[index].signed else other]
            if np.all(signed >= 0):
                sign = 1
            elif np.all(signed <= 0):
                sign = -1
            else:
                continue
            for prior, prior_weights in configurations.copy():
                alternate = prior.copy()
                alternate[pos] = other
                weights = prior_weights.copy()
                weights[pos] *= sign
                configurations.append((alternate, weights))

        out = []
        for terms, weights in configurations:
            # Prefer compact rational constants only for numerically exact fits.
            simple = [Fraction(float(v)).limit_denominator(len(y)) for v in (offset, *weights)]
            predicted = float(simple[0]) + table[:, terms] @ np.asarray(simple[1:], dtype=float)
            if (
                np.linalg.norm(predicted - y)
                <= np.linalg.norm(y - y.mean()) * len(y) * np.finfo(float).eps
            ):
                coefficients = [sp.Rational(v.numerator, v.denominator) for v in simple]
            else:
                coefficients = [sp.Float(float(v), 17) for v in (offset, *weights)]
            law = coefficients[0] + sum(
                w * atoms[i].expression for i, w in zip(terms, coefficients[1:], strict=True)
            )
            meta = {
                "geometry_terms": [atoms[i].name for i in terms],
                "orientation_sensitive": any(atoms[i].signed for i in terms),
                "mirror_ambiguous": len(configurations) > 1,
                "selection_pool_size": tried,
                "feature_count": len(valid),
            }
            out.append(
                formula_proposal(
                    self.proposer_id,
                    str(law),
                    self.columns,
                    meta,
                    archetype=StrategyArchetype.PHYSICAL_INVARIANT,
                )
            )
        return out
