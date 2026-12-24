"""Generic symbolic-ODE to directed-rounding interval Taylor + Picard encloser.

Status: experimental

Compiles arbitrary symbolic ODE systems ``dx_i/dt = f_i(x, p)`` parsed strictly
via ``apedp_dyn.safety.safe_parse_expr`` into a fixed-point computational DAG
supporting both naive interval Taylor steps and Jacobian-centered mean-value
steps (reducing interval wrapping blow-up on nonlinear dynamics).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction as Q
from math import prod
from typing import Any

import sympy as sp

from apedp_dyn.interval_ode.interval_math import (
    ONE,
    ZERO,
    Interval,
    S,
    add,
    div_int,
    exp_iv,
    hull,
    interval,
    inv,
    midpoint_iv,
    mul,
    neg,
    sin_cos_iv,
    square,
    sub,
    sum_i,
    to_float_bounds,
    width,
)
from apedp_dyn.safety import safe_parse_expr


@dataclass(frozen=True)
class ODECandidate:
    """Symbolic autonomous ODE system ``dx_i/dt = rhs[i](state_names, param_names)``."""

    name: str
    state_names: tuple[str, ...]
    rhs_exprs: tuple[str, ...]
    param_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.state_names or len(self.state_names) != len(self.rhs_exprs):
            raise ValueError("ODECandidate requires nonempty aligned state_names and rhs_exprs")
        if len(set(self.state_names)) != len(self.state_names):
            raise ValueError("duplicate state_names")
        if len(set(self.param_names)) != len(self.param_names):
            raise ValueError("duplicate param_names")
        if set(self.state_names) & set(self.param_names):
            raise ValueError("state_names and param_names must be disjoint")


class ODEGraph:
    """Compiled fixed-point Taylor DAG for a symbolic ODE system."""

    def __init__(self, n_states: int, n_params: int) -> None:
        self.n_states = n_states
        self.n_params = n_params
        self.n_inputs = n_states + n_params
        self.nodes: list[tuple[Any, ...]] = [("input", i) for i in range(self.n_inputs)]
        self.output: list[int] = []
        self._const_cache: dict[Interval, int] = {}

    def const(self, v: Interval) -> int:
        if v in self._const_cache:
            return self._const_cache[v]
        idx = len(self.nodes)
        self.nodes.append(("const", v))
        self._const_cache[v] = idx
        return idx

    def _is_zero(self, idx: int) -> bool:
        return self.nodes[idx] == ("const", ZERO)

    def add_node(self, a: int, b: int) -> int:
        if self._is_zero(a):
            return b
        if self._is_zero(b):
            return a
        idx = len(self.nodes)
        self.nodes.append(("add", a, b))
        return idx

    def neg_node(self, a: int) -> int:
        if self._is_zero(a):
            return a
        idx = len(self.nodes)
        self.nodes.append(("neg", a))
        return idx

    def sub_node(self, a: int, b: int) -> int:
        return self.add_node(a, self.neg_node(b))

    def cscale_node(self, a: int, v: Interval) -> int:
        if v == ZERO or self._is_zero(a):
            return self.const(ZERO)
        if v == ONE:
            return a
        if v == (-S, -S):
            return self.neg_node(a)
        idx = len(self.nodes)
        self.nodes.append(("cscale", a, v))
        return idx

    def mul_node(self, a: int, b: int) -> int:
        if self._is_zero(a) or self._is_zero(b):
            return self.const(ZERO)
        if a == b:
            return self.sqr_node(a)
        idx = len(self.nodes)
        self.nodes.append(("mul", a, b))
        return idx

    def sqr_node(self, a: int) -> int:
        if self._is_zero(a):
            return a
        idx = len(self.nodes)
        self.nodes.append(("sqr", a))
        return idx

    def inv_node(self, a: int) -> int:
        idx = len(self.nodes)
        self.nodes.append(("inv", a))
        return idx

    def exp_node(self, a: int) -> int:
        idx = len(self.nodes)
        self.nodes.append(("exp", a))
        return idx

    def sincos_node(self, a: int) -> tuple[int, int]:
        sin_idx = len(self.nodes)
        cos_idx = sin_idx + 1
        self.nodes.append(("sin", a, cos_idx))
        self.nodes.append(("cos", a, sin_idx))
        return sin_idx, cos_idx

    def eval_series(self, y: list[Interval], params: list[Interval], degree: int) -> list[list[Interval]]:
        """Compute exact outward-rounded Taylor coefficients ``0..degree`` of state vector ``y``."""
        coef: list[list[Interval]] = [[v] for v in y] + [[p] for p in params] + [[] for _ in self.nodes[self.n_inputs :]]
        for k in range(degree):
            # Parameters are constant in time: derivative orders k >= 1 are identically ZERO.
            if k >= 1:
                for p_i in range(self.n_states, self.n_inputs):
                    coef[p_i].append(ZERO)
            for i in range(self.n_inputs, len(self.nodes)):
                node = self.nodes[i]
                tag = node[0]
                if tag == "const":
                    v = node[1] if k == 0 else ZERO
                elif tag == "add":
                    v = add(coef[node[1]][k], coef[node[2]][k])
                elif tag == "neg":
                    v = neg(coef[node[1]][k])
                elif tag == "cscale":
                    v = mul(coef[node[1]][k], node[2])
                elif tag == "sqr":
                    a = coef[node[1]]
                    if k == 0:
                        v = square(a[0])
                    else:
                        half = (k + 1) // 2
                        s_iv = sum_i([mul(a[j], a[k - j]) for j in range(half)])
                        v = (2 * s_iv[0], 2 * s_iv[1])
                        if k % 2 == 0:
                            v = add(v, square(a[half]))
                elif tag == "mul":
                    a = coef[node[1]]
                    b = coef[node[2]]
                    v = sum_i([mul(a[j], b[k - j]) for j in range(k + 1)])
                elif tag == "inv":
                    a = coef[node[1]]
                    u = coef[i]
                    inv_a0 = inv(a[0])
                    if k == 0:
                        v = inv_a0
                    else:
                        acc = sum_i([mul(a[j], u[k - j]) for j in range(1, k + 1)])
                        v = neg(mul(inv_a0, acc))
                elif tag == "exp":
                    a = coef[node[1]]
                    e = coef[i]
                    if k == 0:
                        v = exp_iv(a[0])
                    else:
                        # k * e_k = sum_{j=1}^k j * a_j * e_{k-j}
                        terms = [mul((j * a[j][0], j * a[j][1]), e[k - j]) for j in range(1, k + 1)]
                        v = div_int(sum_i(terms), k)
                elif tag == "sin":
                    a = coef[node[1]]
                    cos_c = coef[node[2]]
                    if k == 0:
                        s0, _ = sin_cos_iv(a[0])
                        v = s0
                    else:
                        # k * s_k = sum_{j=1}^k j * a_j * c_{k-j}
                        terms = [mul((j * a[j][0], j * a[j][1]), cos_c[k - j]) for j in range(1, k + 1)]
                        v = div_int(sum_i(terms), k)
                elif tag == "cos":
                    a = coef[node[1]]
                    sin_c = coef[node[2]]
                    if k == 0:
                        _, c0 = sin_cos_iv(a[0])
                        v = c0
                    else:
                        # k * c_k = -sum_{j=1}^k j * a_j * s_{k-j}
                        terms = [mul((j * a[j][0], j * a[j][1]), sin_c[k - j]) for j in range(1, k + 1)]
                        v = neg(div_int(sum_i(terms), k))
                else:
                    raise ValueError(f"unknown DAG node {tag!r}")
                coef[i].append(v)
            for s_i, out_idx in enumerate(self.output):
                coef[s_i].append(div_int(coef[out_idx][k], k + 1))
        return coef[: self.n_states]

    def eval_value(self, y: list[Interval], params: list[Interval]) -> list[Interval]:
        """Evaluate ``f(y, params)`` (order-0 RHS values only)."""
        series = self.eval_series(y, params, 1)
        return [s[1] for s in series]


def _sympy_to_dag(expr: sp.Expr, g: ODEGraph, sym_idx: dict[sp.Symbol, int]) -> int:
    if isinstance(expr, sp.Symbol):
        if expr not in sym_idx:
            raise ValueError(f"undeclared symbol {expr} in ODE expression")
        return sym_idx[expr]
    if expr.is_Number:
        if isinstance(expr, sp.Rational):
            return g.const(interval(Q(int(expr.p), int(expr.q))))
        return g.const(interval(str(float(expr))))
    if isinstance(expr, sp.Add):
        args = [_sympy_to_dag(a, g, sym_idx) for a in expr.args]
        cur = args[0]
        for nxt in args[1:]:
            cur = g.add_node(cur, nxt)
        return cur
    if isinstance(expr, sp.Mul):
        num_const = Q(1)
        factors: list[int] = []
        for a in expr.args:
            if isinstance(a, sp.Rational):
                num_const *= Q(int(a.p), int(a.q))
            elif a.is_Number:
                factors.append(g.const(interval(str(float(a)))))
            else:
                factors.append(_sympy_to_dag(a, g, sym_idx))
        if not factors:
            return g.const(interval(num_const))
        cur = factors[0]
        for nxt in factors[1:]:
            cur = g.mul_node(cur, nxt)
        if num_const != 1:
            cur = g.cscale_node(cur, interval(num_const))
        return cur
    if isinstance(expr, sp.Pow):
        base_e, exp_e = expr.args
        if isinstance(exp_e, sp.Integer):
            k = int(exp_e)
            b_idx = _sympy_to_dag(base_e, g, sym_idx)
            if k == 0:
                return g.const(ONE)
            if k < 0:
                b_idx = g.inv_node(b_idx)
                k = -k
            res: int | None = None
            pwr = b_idx
            while k > 0:
                if k & 1:
                    res = pwr if res is None else g.mul_node(res, pwr)
                k >>= 1
                if k > 0:
                    pwr = g.sqr_node(pwr)
            assert res is not None
            return res
        raise ValueError(f"non-integer power {expr} unsupported in exact interval DAG")
    if expr.func is sp.exp:
        return g.exp_node(_sympy_to_dag(expr.args[0], g, sym_idx))
    if expr.func is sp.sin:
        s_idx, _ = g.sincos_node(_sympy_to_dag(expr.args[0], g, sym_idx))
        return s_idx
    if expr.func is sp.cos:
        _, c_idx = g.sincos_node(_sympy_to_dag(expr.args[0], g, sym_idx))
        return c_idx
    raise ValueError(f"unsupported symbolic node {type(expr).__name__} in ODE expression")


@dataclass
class CompiledODE:
    """Compiled symbolic ODE plus compiled symbolic Jacobian for centered mean-value steps."""

    candidate: ODECandidate
    graph: ODEGraph
    jac_graphs: tuple[ODEGraph, ...]  # row i computes [df_i/dx_0, ..., df_i/dx_{n-1}]


def compile_ode(candidate: ODECandidate) -> CompiledODE:
    """Safely parse and compile a symbolic ODE + its exact Jacobian DAGs."""
    all_names = (*candidate.state_names, *candidate.param_names)
    sym_map = {name: sp.Symbol(name) for name in all_names}
    sym_idx = {sym_map[name]: i for i, name in enumerate(all_names)}
    parsed = [safe_parse_expr(expr_str, extra_symbols=sym_map) for expr_str in candidate.rhs_exprs]

    g = ODEGraph(len(candidate.state_names), len(candidate.param_names))
    g.output = [_sympy_to_dag(e, g, sym_idx) for e in parsed]

    # Compile symbolic Jacobian row DAGs for mean-value Taylor centering (reduces wrapping effect).
    jac_rows: list[ODEGraph] = []
    state_syms = [sym_map[s] for s in candidate.state_names]
    for e in parsed:
        jg = ODEGraph(len(candidate.state_names), len(candidate.param_names))
        jg.output = [_sympy_to_dag(sp.diff(e, s_sym), jg, sym_idx) for s_sym in state_syms]
        jac_rows.append(jg)
    return CompiledODE(candidate=candidate, graph=g, jac_graphs=tuple(jac_rows))


def _picard_step(
    compiled: CompiledODE,
    y: list[Interval],
    params: list[Interval],
    h: Q,
    order: int,
    *,
    centered: bool = True,
) -> list[Interval]:
    """Single rigorous Taylor + Picard step, optionally intersecting with a mean-value centered bound."""
    g = compiled.graph
    hbox = interval(Q(0), h)
    hpt = interval(h)
    tube = [(a - S // 1000, b + S // 1000) for a, b in y]
    for _ in range(14):
        slopes = g.eval_value(tube, params)
        image = [add(a, mul(hbox, b)) for a, b in zip(y, slopes, strict=True)]
        if all(t[0] < im[0] and im[1] < t[1] for t, im in zip(tube, image, strict=True)):
            break
        tube = [
            (
                min(t[0], im[0]) - max(S // 10000, width(im) // 8),
                max(t[1], im[1]) + max(S // 10000, width(im) // 8),
            )
            for t, im in zip(tube, image, strict=True)
        ]
    else:
        raise ArithmeticError("Picard inclusion tube not admitted")

    terms = g.eval_series(y, params, order)
    tail = g.eval_series(tube, params, order + 1)
    naive_next: list[Interval] = []
    for series, r in zip(terms, tail, strict=True):
        v = r[-1]
        for c in reversed(series):
            v = add(c, mul(hpt, v))
        naive_next.append(v)

    if not centered or all(width(iv) == 0 for iv in y):
        return naive_next

    # Mean-value / centered Taylor enclosure around midpoint m of y (and midpoint p_mid of params):
    # y_next in phi(m) + (I + h * J(tube)) * (y - m) + (h^2/2 ...) bounded rigorously by
    # evaluating phi(m, params) via exact Taylor + remainder, and adding the exact differential enclosure
    # for the initial-condition perturbation dy = y - m using Picard bound on J(tube) * (tube - tube_m).
    y_mid = [midpoint_iv(iv) for iv in y]
    dy = [sub(yi, mi) for yi, mi in zip(y, y_mid, strict=True)]
    # Check Picard tube for midpoint trajectory (reusing outer tube since y_mid in y <= tube).
    mid_terms = g.eval_series(y_mid, params, order)
    mid_tail = g.eval_series(tube, params, order + 1)
    mid_next: list[Interval] = []
    for series, r in zip(mid_terms, mid_tail, strict=True):
        v = r[-1]
        for c in reversed(series):
            v = add(c, mul(hpt, v))
        mid_next.append(v)

    # Rigorous Lohner / mean-value variational flow enclosure around y_mid:
    # By MVT, phi_h(y, p) - phi_h(y_mid, p) = (int_0^1 M_theta(h) dtheta) (y - y_mid),
    # where M'(t) = J_y(y_theta(t), p) M(t), M(0) = I.
    # For any verified Picard matrix box M_tube >= I + [0, h] * J_box * M_tube,
    # iterating the integral equation three times yields the exact inclusion:
    #   M(h) in I + h * J_box + (h^2 / 2) * J_box^2 + (h^3 / 6) * J_box^3 * M_tube.
    n = len(y)
    j_mat: list[list[Interval]] = [jg.eval_value(tube, params) for jg in compiled.jac_graphs]

    def _mat_mul(a: list[list[Interval]], b: list[list[Interval]]) -> list[list[Interval]]:
        return [
            [sum_i([mul(a[i][k], b[k][j]) for k in range(n)]) for j in range(n)]
            for i in range(n)
        ]

    def _mat_scale(s_iv: Interval, a: list[list[Interval]]) -> list[list[Interval]]:
        return [[mul(s_iv, a[i][j]) for j in range(n)] for i in range(n)]

    def _mat_add(a: list[list[Interval]], b: list[list[Interval]]) -> list[list[Interval]]:
        return [[add(a[i][j], b[i][j]) for j in range(n)] for i in range(n)]

    eye: list[list[Interval]] = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    m_tube: list[list[Interval]] = [
        [(eye[i][j][0] - S // 4, eye[i][j][1] + S // 4) for j in range(n)]
        for i in range(n)
    ]
    m_admitted = False
    for _ in range(12):
        jm = _mat_mul(j_mat, m_tube)
        m_img = _mat_add(eye, _mat_scale(hbox, jm))
        if all(
            m_tube[i][j][0] <= m_img[i][j][0] and m_img[i][j][1] <= m_tube[i][j][1]
            for i in range(n)
            for j in range(n)
        ):
            m_admitted = True
            m_tube = m_img
            break
        m_tube = [
            [
                (
                    min(m_tube[i][j][0], m_img[i][j][0]) - max(1, width(m_img[i][j]) // 4),
                    max(m_tube[i][j][1], m_img[i][j][1]) + max(1, width(m_img[i][j]) // 4),
                )
                for j in range(n)
            ]
            for i in range(n)
        ]

    if not m_admitted:
        return naive_next

    j2 = _mat_mul(j_mat, j_mat)
    j3 = _mat_mul(j2, j_mat)
    j3m = _mat_mul(j3, m_tube)
    h2_2 = interval(h * h / 2)
    h3_6 = interval(h * h * h / 6)
    m_end = _mat_add(
        _mat_add(eye, _mat_scale(hpt, j_mat)),
        _mat_add(_mat_scale(h2_2, j2), _mat_scale(h3_6, j3m)),
    )
    # Apply M_end * dy to obtain the rigorous centered step enclosure.
    z_end = [sum_i([mul(m_end[i][j], dy[j]) for j in range(n)]) for i in range(n)]

    # Tight intersection of naive and centered enclosures (both are guaranteed supersets of true flow!).
    tight: list[Interval] = []
    for nv, mv, zv in zip(naive_next, mid_next, z_end, strict=True):
        cv = add(mv, zv)
        lo = max(nv[0], cv[0])
        hi = min(nv[1], cv[1])
        if lo > hi:
            return naive_next
        tight.append((lo, hi))
    return tight


@dataclass(frozen=True)
class TrajectoryEnclosure:
    """Rigorous interval trajectory evaluated at requested sample times."""

    candidate_name: str
    times: tuple[Q, ...]
    states: tuple[tuple[Interval, ...], ...]
    steps: int
    centered: bool


def integrate_ode(
    compiled: CompiledODE,
    y0: Sequence[Interval | int | float | str | Q],
    params: Sequence[Interval | int | float | str | Q],
    sample_times: Sequence[Q | str | int | float],
    *,
    h: Q = Q(1, 10),
    order: int = 10,
    max_steps: int = 2000,
    max_width: int = 50 * S,
    centered: bool = True,
) -> TrajectoryEnclosure:
    """Rigorously enclose the ODE flow at all requested ascending ``sample_times``."""
    if len(y0) != compiled.graph.n_states or len(params) != compiled.graph.n_params:
        raise ValueError("y0/params length mismatch with compiled ODE")
    if type(order) is not int or not 3 <= order <= 16:
        raise ValueError("order must be int in [3, 16]")
    if type(max_steps) is not int or not 1 <= max_steps <= 20000:
        raise ValueError("invalid max_steps")
    times = tuple(sorted(Q(str(t)) if isinstance(t, float) else Q(t) for t in sample_times))
    if not times or times[0] < 0:
        raise ValueError("sample_times must be nonempty and >= 0")

    def _to_iv(v: Interval | int | float | str | Q) -> Interval:
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], int) and isinstance(v[1], int):
            return v
        return interval(v)

    y = [_to_iv(v) for v in y0]
    p_ivs = [_to_iv(v) for v in params]
    t = Q(0)
    steps = 0
    recorded: list[tuple[Interval, ...]] = []
    for target_t in times:
        while t < target_t:
            dt = min(Q(h), target_t - t)
            if steps >= max_steps:
                raise ArithmeticError("step budget exhausted")
            y = _picard_step(compiled, y, p_ivs, dt, order, centered=centered)
            if any(width(iv) > max_width for iv in y):
                raise ArithmeticError("enclosure width exceeded max_width")
            t += dt
            steps += 1
        recorded.append(tuple(y))
    return TrajectoryEnclosure(
        candidate_name=compiled.candidate.name,
        times=times,
        states=tuple(recorded),
        steps=steps,
        centered=centered,
    )


@dataclass(frozen=True)
class ParameterCoverCell:
    """One verified parameter sub-box and its trajectory enclosure."""

    param_box: tuple[tuple[Q, Q], ...]
    enclosure: TrajectoryEnclosure


@dataclass(frozen=True)
class ParameterBoxCover:
    """Verified adaptive parameter-box partition for one ODE candidate."""

    candidate_name: str
    status: str
    cells: tuple[ParameterCoverCell, ...]
    attempts: int


def enclose_parameter_box(
    compiled: CompiledODE,
    y0: Sequence[Interval | int | float | str | Q],
    param_box: Sequence[tuple[Q | str | int | float, Q | str | int | float]],
    sample_times: Sequence[Q | str | int | float],
    *,
    max_target_width: Q = Q(1, 5),
    max_cells: int = 32,
    h: Q = Q(1, 10),
    order: int = 10,
    centered: bool = True,
) -> ParameterBoxCover:
    """Adaptively bisect a continuous parameter box until every cell clears ``max_target_width``."""
    if len(param_box) != compiled.graph.n_params:
        raise ValueError("param_box arity mismatch")
    root = tuple(
        (Q(str(a)) if isinstance(a, float) else Q(a), Q(str(b)) if isinstance(b, float) else Q(b))
        for a, b in param_box
    )
    if any(a > b for a, b in root):
        raise ValueError("reversed parameter bounds")
    if not root:
        enc0 = integrate_ode(compiled, y0, [], sample_times, h=h, order=order, centered=centered)
        return ParameterBoxCover(compiled.candidate.name, "covered", (ParameterCoverCell((), enc0),), 1)

    spans = [b - a if b > a else Q(1) for a, b in root]
    pending = [root]
    approved: list[ParameterCoverCell] = []
    tried = 0
    w_lim = int(Q(max_target_width) * S)

    while pending and tried < max_cells:
        box = pending.pop()
        tried += 1
        p_ivs = [interval(a, b) for a, b in box]
        enc: TrajectoryEnclosure | None = None
        try:
            enc = integrate_ode(compiled, y0, p_ivs, sample_times, h=h, order=order, centered=centered)
            worst_w = max(width(iv) for st in enc.states for iv in st)
        except ArithmeticError:
            enc = None
            worst_w = w_lim + 1
        if enc is not None and worst_w <= w_lim:
            approved.append(ParameterCoverCell(box, enc))
            continue
        axis = max(range(len(box)), key=lambda i: (box[i][1] - box[i][0]) / spans[i])
        if box[axis][0] == box[axis][1]:
            pending.append(box)
            break
        mid = (box[axis][0] + box[axis][1]) / 2
        left = list(box)
        left[axis] = (box[axis][0], mid)
        right = list(box)
        right[axis] = (mid, box[axis][1])
        pending.extend((tuple(right), tuple(left)))

    if not pending:
        # Exact non-overlap + volume completeness check for axis-aligned sub-boxes.
        boxes = [c.param_box for c in approved]
        for i, b1 in enumerate(boxes):
            for b2 in boxes[i + 1 :]:
                if all(max(b1[d][0], b2[d][0]) < min(b1[d][1], b2[d][1]) for d in range(len(root))):
                    raise ArithmeticError("overlapping parameter boxes")
        vol = sum(prod(b[d][1] - b[d][0] for d in range(len(root)) if root[d][1] > root[d][0]) for b in boxes)
        want_vol = prod(root[d][1] - root[d][0] for d in range(len(root)) if root[d][1] > root[d][0])
        if vol != want_vol:
            raise ArithmeticError("incomplete parameter box cover")
        return ParameterBoxCover(compiled.candidate.name, "covered", tuple(approved), tried)
    return ParameterBoxCover(compiled.candidate.name, "unresolved", tuple(approved), tried)


def trajectory_hull_floats(cover: ParameterBoxCover) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Return outer float hulls across all cells in a covered ``ParameterBoxCover``."""
    if cover.status != "covered" or not cover.cells:
        raise ValueError("cover must be complete")
    n_t = len(cover.cells[0].enclosure.states)
    n_s = len(cover.cells[0].enclosure.states[0])
    out: list[tuple[tuple[float, float], ...]] = []
    for ti in range(n_t):
        row: list[tuple[float, float]] = []
        for si in range(n_s):
            acc = cover.cells[0].enclosure.states[ti][si]
            for cell in cover.cells[1:]:
                acc = hull(acc, cell.enclosure.states[ti][si])
            row.append(to_float_bounds(acc))
        out.append(tuple(row))
    return tuple(out)
