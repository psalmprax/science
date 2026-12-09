"""A proposer that looks for a linear differential equation the target satisfies in its one input, and proposes its solutions.

Status: experimental

**Not in force. Development only: nothing here has been tested blind.**

**Why.** ``implicit_form`` writes laws that are short as polynomial relations and
cannot write an exponential, a logarithm or a sine. Those laws are short in
another language. Differentiate ``y = a*x**b`` once and twice and both constants
can be eliminated: every power law satisfies ``x*y*y'' - x*y'**2 + y*y' = 0``,
and the linear form of the same fact is ``x*y' - b*y = 0``, linear in ``y`` with
one number left in a coefficient. Laws built from powers, exponentials,
logarithms, sines and ratios of polynomials satisfy such linear equations with
polynomial coefficients (they are holonomic): ``a*x**b + c`` satisfies
``x*y'' + (1 - b)*y' = 0``, ``a*exp(-b*x)*cos(c*x)`` satisfies
``y'' + 2*b*y' + (b**2 + c**2)*y = 0``, ``a*x/(b + x)`` satisfies
``x*(b + x)*y' - b*y = 0``. The equation's coefficients are the null vector of a
matrix built from the rows: finding them is linear algebra, not a search over
formulas. A November 2026 preprint (Vitrify Exact Learning, Irwin, Mathiasen and
Etminan) does this on precise data; by its own record it finds almost nothing at
benchmark noise. This proposer uses the same algebra in two ways.

* **Exact**: a set of terms whose equation fits the rows within what the noise
  and the integration error explain, with no second solution as good, whose
  refitted solution fits the rows within the noise too, on rows whose spread is
  more than ``WITHIN_NOISE`` times their noise (``informative``). Such a
  proposal carries ``exact=True`` in its metadata. Nothing else follows from the
  flag: the proposal goes to confirmation like any other.
* **Ranked** (the "middle route" of 9 December 2026): where no equation fits
  within the noise, the sets that come closest are still proposed, best first,
  on the guess that they name the right family (power law, exponential,
  oscillation) even when they do not fit exactly. Every constant is refitted,
  so a family that is right with wrong numbers can still be confirmed. How
  often the guess held in development is below; nothing beyond that is claimed.

**What.** One input ``x``, scaled by its median size, and the target. Rows are
sorted by ``x``; the cubic spline through them is integrated exactly
(Gauss-Legendre between rows) against smooth test functions on ``WINDOWS``
overlapping windows (``(1 - s**2)**BUMP_POWER`` times Legendre polynomials), so
every derivative falls on the test function and none is taken of the noisy rows
(the weak form, as in weak SINDy). A column is one term ``x**j * d^k y/dx^k``
(``k <= MAX_ORDER``, ``j <= MAX_DEGREE``); every set of one to ``MAX_TERMS``
columns with at least one derivative is fitted by its smallest singular vector.
A set's residual is compared with what the rows' noise (estimated from the rows,
or given as ``precision``) and the interpolation error (the same integrals
against the spline through every second row, divided by 15) predict for the
same coefficients. Sets are ranked by the log of that ratio plus
``PARAMETER_PRICE`` per number in the solution (the equation's order plus its
terms, less one). The ``ATTEMPTS`` leading sets are solved when they fall in one
of four classes: polynomial (only derivatives of one order), first order
(``y = C*exp(-integral(p0/p1))``, by partial fractions), constant coefficients
(exponentials, sines, polynomials from the characteristic roots) and
equidimensional, every term ``x**(k + e) * d^k y`` (powers, logarithms). Every
number of each solution is refitted to the rows by least squares, and the
solutions are proposed in order of BIC on the rows, with the noise as a floor
(fits closer than the noise count as equally good).

**Development numbers** (``scripts/study_differential_form.py``, 9 December 2026;
the builder's own 15 laws, 5 seeds, 200 rows; not a blind test). On the 13 laws
within reach, the first proposal had the law's form in 65/65 tables without
noise, 57/65 at noise 0.1 % of the spread, 51/65 at 1 % and 42/65 at 5 %. A
library search told that the answer was among its twenty families did better
from 0.1 % on: 64/65, 64/65, 65/65 and 64/65. What the library cannot give is
the flag: the first proposal carried ``exact=True`` in 65, 48, 20 and 7 of
those tables, and was the law in all of them but one, at 5 % noise. On the two
laws out of reach (logistic, ``tanh``) no first proposal carried it. A logarithm
plus a constant was lost from 0.1 % noise on, and a power plus a constant,
a reciprocal and a saturation curve fell to 1/5, 1/5 and 0/5 at 5 %. About half
a second per table on one core.

**What it cannot propose.** A law with more than one input (see
``discovery_l2/slice_measurement.py`` for laws where inputs can be set one at a
time); a law that satisfies no short linear equation with polynomial
coefficients (a logistic curve, ``tanh``: they are not holonomic); an equation
outside the three classes (Bessel and Airy forms, hypergeometric operators): it
is fitted and recorded in ``last_run`` but not proposed. On such tables it still
proposes the closest families, and the referee's refusals stand between them and
a report.

**Names.** The input's name is written into every formula proposed, and formulas
are parsed again downstream, so a name that is not a plain name
(``safety.plain_names``) is refused here, whatever the caller checked before.

**Noise.** The weak form never differentiates the rows, but a law with three
constants needs an equation of third order, and the test functions' third
derivatives weigh the noise heavily. The exact flag is meant for precise or
simulated rows; on observed rows expect ranked proposals only.
"""
from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from numpy.polynomial import Polynomial
from numpy.polynomial import legendre as npleg
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from apedp_dyn import safety
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers.composed import formula_proposal

MAX_ORDER = 3              #: highest derivative in an equation (a law with three free constants)
MAX_DEGREE = 2             #: highest power of x in a coefficient
MAX_TERMS = 4              #: terms in one equation, at most
WINDOWS = 6                #: overlapping windows over the range of x
TESTS_PER_WINDOW = 6       #: test functions per window (Legendre degrees 0..5)
BUMP_POWER = MAX_ORDER + 1 #: test functions vanish with their first MAX_ORDER derivatives at a window's ends
MIN_ROWS = 30              #: fewer rows than this: nothing is proposed
MIN_WINDOW_ROWS = 8        #: a window with fewer rows gives no equations
WITHIN_NOISE = 3.0         #: a residual at most this many times the predicted one fits "within the noise"
UNIQUE_GAP = 10.0          #: the second-best solution of the same set must be this much worse for the flag
PARAMETER_PRICE = 0.35     #: price of one more free constant in the family, in natural-log units of the ratio
PROPOSALS = 6              #: formulas proposed, at most
ATTEMPTS = 120             #: leading sets solved for one table, at most
DIGITS = 10                #: significant digits written for a number; the route refits them
SAME = 1e-7                #: two formulas whose values differ by less than this share of the spread are one
ROOT_MERGE = 1e-4          #: characteristic or indicial roots closer than this (relative) are one repeated root
REAL_ROOT = 1e-6           #: a root whose imaginary part is below this share of its size is real
ZERO_ROOT = 1e-5           #: a root this close to zero is zero (a constant or a logarithm, not x**1e-7)
REFIT_EVALUATIONS = 200    #: evaluations to refit one candidate's numbers to the rows before ranking
MEDIAN_CHI2_1 = 0.4549364231195724   #: the median of a chi-square variable of one degree of freedom

Column = tuple[int, int]   # (k, j): the term u**j * d^k Y / du^k


@dataclass(frozen=True)
class WeakForm:
    """The rows' equations: ``M @ a ≈ 0`` for an equation with coefficients ``a`` over ``columns``."""
    columns: tuple[Column, ...]
    M: np.ndarray            #: windows*tests by columns, the integrals (corrected for the integration step)
    quad: np.ndarray         #: the integration error of each entry, estimated
    weights: np.ndarray      #: rows of M by columns by data rows: how each data row enters each entry


@dataclass(frozen=True)
class FittedSet:
    support: tuple[int, ...]          #: positions in ``WeakForm.columns``
    coefficients: np.ndarray          #: unit vector over the support (scaled units)
    ratio: float                      #: residual over the residual the noise and integration error predict
    second_ratio: float               #: the same for the second-best solution of the set (inf for one term)
    score: float
    parameters: int                   #: free constants of the family: the order plus the terms beyond the first

    @property
    def within_noise(self) -> bool:
        return self.ratio <= WITHIN_NOISE and self.second_ratio >= UNIQUE_GAP * max(self.ratio, 1.0)


def noise_level(u: np.ndarray, Y: np.ndarray) -> float:
    """The rows' noise, from three-point pseudo-residuals (Gasser, Sroka and Jennen-Steinmetz, 1986); rows sorted by u.

    The median of the squared pseudo-residuals, not their mean: one gross outlier would otherwise raise the estimate
    until every equation, a constant among them, fitted "within the noise" (red team, 9 December 2026).
    """
    span = u[2:] - u[:-2]
    ok = span > 0
    if not np.any(ok):
        return float(np.std(Y))
    a = (u[2:] - u[1:-1])[ok] / span[ok]
    b = (u[1:-1] - u[:-2])[ok] / span[ok]
    eps = a * Y[:-2][ok] + b * Y[2:][ok] - Y[1:-1][ok]
    return float(math.sqrt(np.median(eps * eps / (a * a + b * b + 1.0)) / MEDIAN_CHI2_1))


GAUSS_NODES = 10           #: Gauss-Legendre nodes per interval between rows: exact for the spline times a test function
MAX_FIT_ROWS = 400         #: rows the equations are built from; a larger table is sampled, the same rows every time


def _distinct(u: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows with equal ``u`` merged into their mean (the spline needs increasing abscissae)."""
    keys, inverse = np.unique(u, return_inverse=True)
    if len(keys) == len(u):
        return u, Y
    sums = np.bincount(inverse, weights=Y)
    return keys, sums / np.bincount(inverse)


def _window_nodes(knots: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [lo, hi], one set per interval between knots."""
    edges = np.unique(np.clip(np.concatenate([[lo, hi], knots[(knots > lo) & (knots < hi)]]), lo, hi))
    base, base_w = np.polynomial.legendre.leggauss(GAUSS_NODES)
    mids = (edges[1:] + edges[:-1]) / 2
    halves = (edges[1:] - edges[:-1]) / 2
    nodes = (mids[:, None] + halves[:, None] * base[None, :]).ravel()
    weights = (halves[:, None] * base_w[None, :]).ravel()
    return nodes, weights


def weak_form(u: np.ndarray, Y: np.ndarray, max_order: int = MAX_ORDER, max_degree: int = MAX_DEGREE,
              windows: int = WINDOWS, tests: int = TESTS_PER_WINDOW) -> WeakForm | None:
    """The weak-form matrix of the sorted rows (u, Y); ``None`` when no window has enough rows.

    The integrals are of the test functions against the cubic spline through the rows,
    computed exactly by Gauss-Legendre quadrature between rows. The spline is linear in
    the rows, so each integral is a weighted sum of them (``weights``), which is how the
    rows' noise is carried to each entry. The same integrals against the spline through
    every second row estimate the interpolation error (``quad``): fourth order, so the
    difference is divided by 15.
    """
    columns = tuple((k, j) for k in range(max_order + 1) for j in range(max_degree + 1))
    if len(u) > MAX_FIT_ROWS:          # the spline's basis below is a square matrix of the rows: use prepare() first
        raise ValueError(f"weak_form takes at most {MAX_FIT_ROWS} rows, not {len(u)}")
    u, Y = _distinct(u, Y)
    if len(u) < 4 or not u[-1] > u[0]:
        return None
    lo, hi = float(u[0]), float(u[-1])
    half = (hi - lo) / (windows + 1)
    bump = Polynomial([1.0, 0.0, -1.0]) ** BUMP_POWER
    full = CubicSpline(u, np.eye(len(u)), axis=0)
    coarse_u = u[::2] if u[-1] == u[::2][-1] else np.append(u[::2], u[-1])
    coarse_index = np.append(np.arange(0, len(u), 2), len(u) - 1) if coarse_u.size > u[::2].size else np.arange(0, len(u), 2)
    coarse = CubicSpline(coarse_u, Y[coarse_index])
    M_rows, quad_rows, weight_rows = [], [], []
    for w in range(windows):
        center = lo + half * (w + 1)
        a, b = center - half, center + half
        if int(np.sum((u >= a) & (u <= b))) < MIN_WINDOW_ROWS:
            continue
        nodes, gw = _window_nodes(u, a, b)
        basis_at = full(nodes)                          # nodes by rows: the spline's value from each row
        spline_at = basis_at @ Y
        coarse_at = coarse(nodes)
        s = (nodes - center) / half
        for t in range(tests):
            test = bump * Polynomial(npleg.leg2poly([0] * t + [1]))
            entries, coarse_entries, row_weights = [], [], []
            for k, j in columns:
                poly = test * Polynomial([center, half]) ** j
                if k:
                    poly = poly.deriv(k)
                g = gw * ((-1) ** k / half ** k) * poly(s)
                entries.append(float(g @ spline_at))
                coarse_entries.append(float(g @ coarse_at))
                row_weights.append(g @ basis_at)
            fine = np.array(entries)
            rough = np.array(coarse_entries)
            M_rows.append(fine)
            quad_rows.append(np.abs(fine - rough) / 15.0)
            weight_rows.append(np.array(row_weights))
    if not M_rows:
        return None
    return WeakForm(columns, np.array(M_rows), np.array(quad_rows), np.array(weight_rows))


def _solutions(form: WeakForm, support: tuple[int, ...], sigma: float) -> tuple[np.ndarray, float, float]:
    sub = form.M[:, support]
    norms = np.linalg.norm(sub, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    _, _, vt = np.linalg.svd(sub / norms, full_matrices=False)
    floor = 1e-12 * float(np.linalg.norm(sub)) + 1e-300

    def ratio(v: np.ndarray) -> tuple[np.ndarray, float]:
        a = v / norms
        a = a / np.linalg.norm(a)
        residual = float(np.linalg.norm(sub @ a))
        noise = sigma * float(np.linalg.norm(np.einsum("rci,c->ri", form.weights[:, support, :], a)))
        integration = float(np.linalg.norm(form.quad[:, support] @ np.abs(a)))
        return a, residual / math.hypot(noise, integration, floor)       # hypot: no square underflows to zero

    best, r1 = ratio(vt[-1])
    r2 = ratio(vt[-2])[1] if len(support) > 1 else math.inf
    return best, r1, r2


def ranked_sets(form: WeakForm, sigma: float, max_terms: int = MAX_TERMS) -> list[FittedSet]:
    """Every set of one to ``max_terms`` columns with a derivative, fitted, best score first."""
    derivative = [i for i, (k, _) in enumerate(form.columns) if k >= 1]
    out = []
    for size in range(1, max_terms + 1):
        for support in itertools.combinations(range(len(form.columns)), size):
            if not any(i in derivative for i in support):
                continue
            a, r1, r2 = _solutions(form, support, sigma)
            parameters = max(form.columns[i][0] for i in support) + size - 1
            score = math.log(max(r1, 1.0)) + PARAMETER_PRICE * parameters
            out.append(FittedSet(support, a, r1, r2, score, parameters))
    out.sort(key=lambda fs: (fs.score, fs.ratio))
    return out


# ------------------------------------------------------------------------------------------------
# Solving an equation
# ------------------------------------------------------------------------------------------------

def _clusters(roots: np.ndarray) -> list[tuple[complex, int]]:
    """Roots merged into (root, multiplicity); conjugate pairs are kept once, with positive imaginary part."""
    merged: list[list[complex]] = []
    for r in roots:
        z = complex(r)
        if abs(z.imag) <= REAL_ROOT * max(1.0, abs(z)):
            z = complex(z.real, 0.0)
        for group in merged:
            if abs(group[0] - z) <= ROOT_MERGE * max(1.0, abs(z)):
                group.append(z)
                break
        else:
            merged.append([z])
    out = []
    for group in merged:
        z = complex(np.mean(group))
        if z.imag < 0:
            continue
        if abs(z) <= ZERO_ROOT:
            z = 0j
        out.append((z, len(group)))
    return out


def _num(value: float) -> sp.Float:
    return sp.Float(float(value), DIGITS)


def first_order_solution(p0: Polynomial, p1: Polynomial, u: sp.Symbol) -> sp.Expr | None:
    """A solution of ``p1(u) y' + p0(u) y = 0``: ``exp(-integral(p0 / p1))``, by partial fractions.

    Written out by hand, not by SymPy's integrator, because that integrator fails on
    floating-point coefficients (it cannot decide when a coefficient is zero). ``p1``
    has degree two at most.
    """
    if p1.degree() < 0 or not np.any(p1.coef):
        return None
    quotient, remainder = divmod(-p0, p1)
    exponent: sp.Expr = sum((_num(c) * u ** (i + 1) for i, c in enumerate(quotient.integ().coef[1:])), sp.Integer(0))
    factor: sp.Expr = sp.Integer(1)
    remainder = remainder.trim()
    if remainder.degree() >= 0 and np.any(np.abs(remainder.coef) > 0) and p1.degree() >= 1:
        lead = float(p1.coef[-1])
        roots = p1.roots()
        if p1.degree() == 1:
            factor = (u - _num(float(np.real(roots[0])))) ** _num(float(remainder.coef[0]) / lead)
        else:
            r1, r2 = complex(roots[0]), complex(roots[1])
            e = float(remainder.coef[1]) if len(remainder.coef) > 1 else 0.0
            f = float(remainder.coef[0])
            if abs(r1.imag) > REAL_ROOT * max(1.0, abs(r1)):
                alpha, beta = r1.real, abs(r1.imag)
                shifted = (u - _num(alpha)) ** 2 + _num(beta * beta)
                factor = shifted ** _num(e / (2 * lead)) * sp.exp(
                    _num((f + e * alpha) / (lead * beta)) * sp.atan((u - _num(alpha)) / _num(beta)))
            elif abs(r1.real - r2.real) <= ROOT_MERGE * max(1.0, abs(r1.real)):
                r = (r1.real + r2.real) / 2
                c1 = e / lead
                c2 = (f + e * r) / lead
                factor = (u - _num(r)) ** _num(c1) * sp.exp(-_num(c2) / (u - _num(r)))
            else:
                a, b = r1.real, r2.real
                c1 = (e * a + f) / (lead * (a - b))
                c2 = (e * b + f) / (lead * (b - a))
                factor = (u - _num(a)) ** _num(c1) * (u - _num(b)) ** _num(c2)
    return factor * sp.exp(exponent) if exponent != 0 else factor


def basis(form: WeakForm, fitted: FittedSet, u: sp.Symbol) -> tuple[list[sp.Expr], str] | None:
    """Independent solutions of the fitted equation in ``u``, and the class it was solved as; ``None`` if unsolved."""
    terms = {form.columns[i]: float(c) for i, c in zip(fitted.support, fitted.coefficients, strict=True)}
    big = max(abs(c) for c in terms.values())
    terms = {kj: c for kj, c in terms.items() if abs(c) > 1e-9 * big}
    order = max(k for k, _ in terms)
    if order == 0:
        return None
    ks = {k for k, _ in terms}
    if ks == {order} and order >= 1:                       # only d^k y terms: a polynomial of degree order - 1
        return [u ** i for i in range(order)], "polynomial"
    if order == 1:
        p1 = Polynomial([terms.get((1, j), 0.0) for j in range(MAX_DEGREE + 1)]).trim()
        p0 = Polynomial([terms.get((0, j), 0.0) for j in range(MAX_DEGREE + 1)]).trim()
        solution = first_order_solution(p0, p1, u)
        return ([solution], "first order") if solution is not None else None
    if all(j == 0 for _, j in terms):
        coeffs = [terms.get((k, 0), 0.0) for k in range(order, -1, -1)]
        out: list[sp.Expr] = []
        for root, mult in _clusters(np.roots(coeffs)):
            for i in range(mult):
                lead = u ** i
                if root.imag == 0:
                    out.append(lead * (sp.exp(_num(root.real) * u) if abs(root.real) > 1e-12 else 1))
                else:
                    damp = sp.exp(_num(root.real) * u) if abs(root.real) > 1e-12 else 1
                    out += [lead * damp * sp.cos(_num(root.imag) * u), lead * damp * sp.sin(_num(root.imag) * u)]
        return out, "constant coefficients"
    shifts = {j - k for k, j in terms}
    if len(shifts) == 1:
        indicial = Polynomial([0.0])
        for (k, _), c in terms.items():
            falling = Polynomial([1.0])
            for m in range(k):
                falling = falling * Polynomial([-m, 1.0])
            indicial = indicial + c * falling
        out = []
        for root, mult in _clusters(indicial.roots()):
            for i in range(mult):
                lead = sp.log(u) ** i
                if root.imag == 0:
                    out.append(lead * u ** _num(root.real))
                else:
                    power = u ** _num(root.real)
                    out += [lead * power * sp.cos(_num(root.imag) * sp.log(u)),
                            lead * power * sp.sin(_num(root.imag) * sp.log(u))]
        return out, "equidimensional"
    return None


def _values(expr: sp.Expr, symbol: sp.Symbol, points: np.ndarray) -> np.ndarray | None:
    try:
        fn = sp.lambdify(symbol, expr, "numpy")
        with np.errstate(all="ignore"):
            values = np.asarray(fn(points), dtype=complex) * np.ones(len(points))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if not np.all(np.isfinite(values)) or np.max(np.abs(values.imag)) > 1e-9 * (np.max(np.abs(values.real)) + 1e-300):
        return None
    real: np.ndarray = np.asarray(values.real, dtype=float)
    return real


@dataclass(frozen=True)
class Solved:
    formula: sp.Expr
    values: np.ndarray
    kind: str


def solve_set(form: WeakForm, fitted: FittedSet, x: sp.Symbol, xs: np.ndarray, y: np.ndarray,
              x_scale: float) -> Solved | None:
    """The fitted equation's solutions with their multipliers fitted to the rows, as a formula in ``x``."""
    u = sp.Symbol("u", positive=True)
    solved = basis(form, fitted, u)
    if solved is None:
        return None
    functions, kind = solved
    columns = []
    for f in functions:
        v = _values(f, u, xs / x_scale)
        if v is None:
            return None
        columns.append(v)
    B = np.column_stack(columns)
    mult, *_ = np.linalg.lstsq(B, y, rcond=None)
    if not np.all(np.isfinite(mult)):
        return None
    expr = sum((_num(m) * f for m, f in zip(mult, functions, strict=True)), sp.Integer(0))
    formula = sp.sympify(expr).subs(u, x / _num(x_scale))
    return Solved(formula, B @ mult, kind)


def refit(formula: sp.Expr, x: sp.Symbol, xs: np.ndarray, y: np.ndarray) -> tuple[sp.Expr, np.ndarray] | None:
    """Every number in the formula refitted to the rows by least squares (bounded effort); ``None`` if it fails."""
    numbers = sorted(formula.atoms(sp.Float), key=lambda f: sp.default_sort_key(f))
    if not numbers:
        values = _values(formula, x, xs)
        return (formula, values) if values is not None else None
    params = sp.symbols(f"p0:{len(numbers)}")
    template = formula.xreplace(dict(zip(numbers, params, strict=True)))
    try:
        fn = sp.lambdify([x, *params], template, "numpy")
    except (TypeError, ValueError):
        return None

    def residual(theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            v = np.asarray(fn(xs, *theta), dtype=complex) * np.ones(len(xs))
        out: np.ndarray = np.asarray(v.real - y, dtype=float)
        out[~np.isfinite(out)] = 1e6 * (float(np.std(y)) or 1.0)
        result: np.ndarray = out + 1e6 * np.abs(np.asarray(v.imag, dtype=float))
        return result

    start = np.array([float(f) for f in numbers])
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            fit = least_squares(residual, start, max_nfev=REFIT_EVALUATIONS)
    except (ValueError, FloatingPointError):
        return None
    theta = fit.x if np.all(np.isfinite(fit.x)) else start
    fitted = template.xreplace({p: _num(v) for p, v in zip(params, theta, strict=True)})
    values = _values(fitted, x, xs)
    return (fitted, values) if values is not None else None


@dataclass(frozen=True)
class Rows:
    """The rows a reading works on: sorted, finite, at most ``MAX_FIT_ROWS``, with their scales and noise."""
    xs: np.ndarray
    y: np.ndarray
    u: np.ndarray            #: xs over x_scale
    Y: np.ndarray            #: y over y_scale (unit spread)
    x_scale: float
    y_scale: float
    sigma: float             #: the noise of Y: a share of the target's spread


def prepare(xs: np.ndarray, y: np.ndarray, precision: float | None = None) -> tuple[Rows | None, str]:
    """The rows to read, or ``None`` and why not.

    Every quantity below is bounded by ``MAX_FIT_ROWS`` rows (the spline's basis is a square matrix of the rows), and
    the scales are taken without squaring raw values, so a target near 1e300 does not overflow (red team, 9 December
    2026: a million rows asked for a matrix of 7 TiB, and a target of 1e300 divided by zero).
    """
    xs, y = np.asarray(xs, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(xs) & np.isfinite(y)
    xs, y = xs[keep], y[keep]
    if len(y) < MIN_ROWS:
        return None, f"fewer than {MIN_ROWS} rows"
    order = np.argsort(xs, kind="stable")
    xs, y = xs[order], y[order]
    if len(y) > MAX_FIT_ROWS:
        picked = np.sort(np.random.default_rng(0).choice(len(y), MAX_FIT_ROWS, replace=False))
        xs, y = xs[picked], y[picked]
    x_scale = float(np.median(np.abs(xs)))
    x_scale = x_scale if x_scale > 0 and math.isfinite(x_scale) else 1.0
    peak = float(np.max(np.abs(y)))
    y_scale = peak * float(np.std(y / peak)) if peak > 0 else 0.0
    if not (y_scale > 0 and math.isfinite(y_scale)):
        return None, "the target is constant"
    u, Y = xs / x_scale, y / y_scale
    sigma = abs(float(precision)) / y_scale if precision is not None else noise_level(u, Y)
    return Rows(xs, y, u, Y, x_scale, y_scale, sigma), ""


def informative(sigma: float) -> bool:
    """Whether rows of this noise (a share of the spread) can show anything exact.

    On rows that are mostly noise a constant fits "within the noise", and so does every equation that has constants
    among its solutions: an exact flag there says nothing (red team, 9 December 2026: pure noise, a sine sampled far
    too sparsely, and a table with one gross outlier were each flagged exact, with a constant).
    """
    return sigma * WITHIN_NOISE < 1.0


def rms_over_noise(values: np.ndarray, rows: Rows) -> float:
    """The root mean square of a formula's misses on the rows, over the rows' noise."""
    share = float(np.sqrt(np.mean(((values - rows.y) / rows.y_scale) ** 2)))
    return share / max(rows.sigma, 1e-300)


def bic(values: np.ndarray, rows: Rows, parameters: int) -> float:
    """BIC of a formula on the rows, in the target's own units divided by its spread; misses below the noise are equal."""
    n = len(rows.y)
    mean_square = float(np.mean(((values - rows.y) / rows.y_scale) ** 2))
    return n * math.log(mean_square + rows.sigma ** 2 + 1e-300) + parameters * math.log(n)


class DifferentialFormProposer(ProposerBase):
    """Proposes the solutions of the linear differential equations the rows fit best. One input only. Decides nothing."""

    def __init__(self, proposals: int = PROPOSALS, attempts: int = ATTEMPTS, max_terms: int = MAX_TERMS) -> None:
        self._proposals, self._attempts, self._max_terms = int(proposals), int(attempts), int(max_terms)
        #: what the last call did: noise estimate, sets fitted, and the set behind each proposal
        self.last_run: dict[str, Any] = {}

    @property
    def proposer_id(self) -> str:
        return "differential_form"

    def fit_and_propose(self, train_data: Any, target_col: str | None = None, guesses: Sequence[str] | None = None,
                        precision: float | None = None, **kwargs: Any) -> Sequence[CandidateProposal]:
        """``precision``: the standard error of each row's target, if known; otherwise estimated from the rows."""
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or "target"
        names = [str(c) for c in frame.columns if c != target]
        self.last_run = {"ran": False}
        if len(names) != 1 or target not in frame.columns:
            self.last_run["why_not"] = "needs exactly one input"
            return []
        try:
            safety.plain_names(names)          # the name is written into formulas that are parsed again
        except ValueError as err:
            self.last_run["why_not"] = str(err)
            return []
        try:
            xs = frame[names[0]].to_numpy(dtype=float)
            y = frame[target].to_numpy(dtype=float)
        except (TypeError, ValueError):
            self.last_run["why_not"] = "the input or the target is not numeric"
            return []
        rows, why_not = prepare(xs, y, precision)
        if rows is None:
            self.last_run["why_not"] = why_not
            return []
        xs, y, sigma = rows.xs, rows.y, rows.sigma
        form = weak_form(rows.u, rows.Y)
        if form is None:
            self.last_run["why_not"] = "no window holds enough rows"
            return []
        ranked = ranked_sets(form, sigma, self._max_terms)
        x = sp.Symbol(names[0])
        spread = rows.y_scale
        n = len(y)
        candidates: list[tuple[float, FittedSet, Solved, float]] = []
        unsolved = 0
        for fitted in ranked[: self._attempts]:
            solved = solve_set(form, fitted, x, xs, y, rows.x_scale)
            if solved is None:
                unsolved += 1
                continue
            again = refit(solved.formula, x, xs, y)
            if again is not None:
                solved = Solved(again[0], again[1], solved.kind)
            candidates.append((bic(solved.values, rows, fitted.parameters), fitted, solved,
                               rms_over_noise(solved.values, rows)))
        candidates.sort(key=lambda c: c[0])
        out: list[CandidateProposal] = []
        kept: list[np.ndarray] = []
        behind: list[dict[str, Any]] = []
        for score, fitted, solved, rms_share in candidates:
            if len(out) >= self._proposals:
                break
            if any(float(np.max(np.abs(solved.values - seen))) <= SAME * spread for seen in kept):
                continue
            kept.append(solved.values)
            exact = fitted.within_noise and rms_share <= WITHIN_NOISE and informative(sigma)
            meta = {"place_in_weak_form": ranked.index(fitted) + 1,
                    "terms": [list(form.columns[i]) for i in fitted.support],
                    "coefficients": [float(c) for c in fitted.coefficients], "ratio": fitted.ratio,
                    "second_ratio": fitted.second_ratio, "rows_rms_over_noise": rms_share, "bic": score,
                    "parameters": fitted.parameters, "exact": exact, "class": solved.kind, "noise_share": sigma}
            behind.append(meta)
            out.append(formula_proposal(self.proposer_id, str(solved.formula), names, metadata=meta))
        self.last_run = {"ran": True, "rows": n, "noise_share": sigma, "sets_fitted": len(ranked),
                         "solved": len(candidates), "unsolved_among_leading": unsolved, "proposed": len(out),
                         "behind": behind, "best_ratio": ranked[0].ratio if ranked else None}
        return out
