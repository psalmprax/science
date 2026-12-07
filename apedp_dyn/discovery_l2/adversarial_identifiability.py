"""Adversarial rival synthesis and extrapolation identifiability certification for symbolic discovery.

Status: experimental

**Not in force. Development research module.** This module does not modify the route in force
(``vouched_route_v2``) or any frozen file. It implements a general post-route identifiability
certifier targeting the 1 %-noise wrong-report wall documented in ``docs/WRONG_REPORTS_LEDGER.md``.

**Why passive identifiability hits a wall.** Checking only the search engine's own candidate list
can withhold a wrong approximation only when the search happened to propose a compact rival that
agrees on the observed table ``[low, high]^d`` and disagrees beyond it on the wider domain
(``wider_rows.wide_range``). Every wrong report that survived passive identifiability in rounds 1,
2 and the red-team traps lacked such a rival in the search pool.

**What this module does instead** (using only the observed table ``(X, y)``, the candidate formula
``law``, and any optional candidate pool — never the ground truth):

1. **Pillar 1 — Normalized candidate pool:** simplifies bloated search/external candidates so a
   true or competing form is compared at its compact complexity rather than its unsimplified size.
2. **Pillar 2 — Vocabulary-free parameter-perturbation certificate (GSVD):** computes the exact
   symbolic Jacobian of ``law`` with respect to its numeric constants on ``X`` and on ``X_wide``,
   solves the generalized SVD for the parameter perturbation direction maximizing extrapolation
   divergence per unit in-sample fit degradation, and tests the exact nonlinear perturbed formula
   strictly inside the canonical ``1 - LAST_CHECKS_TEST_LEVEL`` (99 %) F-confidence ellipsoid. If a
   statistically indistinguishable parameter vector within the formula's own family fails
   ``DISCOVERY_ACCURACY_R2`` on ``X_wide``, the formula is certified non-identifiable with zero
   external function vocabulary.
3. **Pillar 3 — Active adversarial symbolic rival synthesis:** directly optimizes compact,
   structurally distinct rivals (``size(g) <= effective_size(law) + size_margin``) on ``(X, y)``
   across canonical extrapolation families (polynomials, Padé [1/1] and [2/1] rationals, power/root,
   exponential decay, late peak ``x*exp(-c*x)``, logistic saturation ``1/(1+exp(-c*(x-d)))``,
   shifted logarithm, and slow sine — all strictly within the search-in-force fair vocabulary by
   default, with optional ``vocabulary="extended"`` adding ``tanh``/``atan`` as rival-only probes).
   For multi-input formulas it performs AST-guided univariate additive-group and multiplicative
   common-factor swaps as well as standalone additive/rational synthesis.

Every refutation emits a constructive witness rival (formula, source, complexity, table error,
wider-range ``R^2``) that anyone can re-evaluate independently.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp
from scipy import optimize, stats

from apedp_dyn.conf.discovery_checks import (
    DISCOVERY_ACCURACY_R2,
    LAST_CHECKS_TEST_LEVEL,
)
from apedp_dyn.discovery_l2 import wider_rows

ERROR_FLOOR = 1e-9
MIN_WIDE_ROWS = 10
MAX_SIMPLIFY_SIZE = 70
MAX_PERTURB_PARAMS = 24
FAIR_VOCABULARY = "fair"
EXTENDED_VOCABULARY = "extended"

# A successful negative search is bounded by the configured test scope; it is not a uniqueness theorem.
ABSTAINED_INSUFFICIENT_EVIDENCE = "ABSTAINED_INSUFFICIENT_EVIDENCE"
REFUTED_BY_CONSTRUCTIVE_RIVAL = "REFUTED_BY_CONSTRUCTIVE_RIVAL"
NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE = "NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE"


@dataclass(frozen=True)
class CertifierConfig:
    """Configuration for the adversarial identifiability certifier."""

    pool_slack: float = 0.5
    synthesis_slack: float = 0.15
    accuracy_r2: float = float(DISCOVERY_ACCURACY_R2)
    perturbation_alpha: float = float(LAST_CHECKS_TEST_LEVEL)
    paired_alpha: float = float(LAST_CHECKS_TEST_LEVEL)
    use_paired_test: bool = True
    error_floor: float = ERROR_FLOOR
    size_margin: int = 0
    wide_seed: int = 7
    wide_draws: int = wider_rows.DRAWS
    enable_pool: bool = True
    enable_perturbation: bool = True
    enable_synthesis: bool = True
    vocabulary: str = FAIR_VOCABULARY
    max_polish_nfev: int = 35
    enable_pool_simplify: bool = True


@dataclass(frozen=True)
class RivalWitness:
    """A concrete rival formula that agrees on the table and disagrees beyond it."""

    formula: str
    source: str
    family: str
    size: int
    table_error: float
    wider_r2: float | None
    error_ratio: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "formula": self.formula,
            "source": self.source,
            "family": self.family,
            "size": self.size,
            "table_error": self.table_error,
            "wider_r2": self.wider_r2,
            "error_ratio": self.error_ratio,
        }


@dataclass(frozen=True)
class IdentifiabilityCertificate:
    """Bounded evidence verdict for one formula; ``certified`` is not a uniqueness theorem."""

    law: str
    certified: bool
    reason: str
    law_size: int
    effective_law_size: int
    table_error: float
    extrapolation_condition: float | None = None
    witness: RivalWitness | None = None
    rivals_tested: int = 0
    refuting_rivals: tuple[RivalWitness, ...] = field(default_factory=tuple)
    status: str = ABSTAINED_INSUFFICIENT_EVIDENCE

    def as_dict(self) -> dict[str, Any]:
        return {
            "law": self.law,
            "certified": self.certified,
            "status": self.status,
            "reason": self.reason,
            "law_size": self.law_size,
            "effective_law_size": self.effective_law_size,
            "table_error": self.table_error,
            "extrapolation_condition": self.extrapolation_condition,
            "witness": None if self.witness is None else self.witness.as_dict(),
            "rivals_tested": self.rivals_tested,
            "refuting_count": len(self.refuting_rivals),
        }


# ---------------------------------------------------------------------------
# Formula parsing, sizing, simplification, and evaluation
# ---------------------------------------------------------------------------


def formula_size(expr: sp.Expr) -> int:
    """Operation plus numeric-constant count, matching the wrong-report ledger."""
    return int(sp.count_ops(expr)) + len(expr.atoms(sp.Float))


def parse_expression(text: str, names: Sequence[str]) -> sp.Expr:
    """Parse ``text`` with explicit symbol locals."""
    return sp.sympify(text, locals={n: sp.Symbol(n) for n in names})


@functools.lru_cache(maxsize=4096)
def _compact_cached(text: str, names: tuple[str, ...], pos_names: tuple[str, ...]) -> sp.Expr:
    expr = parse_expression(text, names)
    raw_size = formula_size(expr)
    best = expr
    best_size = raw_size
    if raw_size > MAX_SIMPLIFY_SIZE:
        return best
    if pos_names:
        pos_map = {sp.Symbol(n): sp.Symbol(n, positive=True) for n in pos_names}
        back_map = {v: k for k, v in pos_map.items()}
        try:
            pos_expr = expr.xreplace(pos_map)
            for cand_raw in (
                sp.powsimp(sp.expand_power_base(pos_expr, force=True), force=True),
                sp.powsimp(pos_expr, force=True),
            ):
                cand_p = cand_raw.xreplace(back_map)
                csize_p = formula_size(cand_p)
                if csize_p <= best_size:
                    best, best_size = cand_p, csize_p
        except (TypeError, ValueError, ArithmeticError, RecursionError):
            pass
    for transform in (sp.factor_terms, sp.cancel):
        try:
            cand = transform(best)
            csize = formula_size(cand)
            if csize < best_size:
                best, best_size = cand, csize
        except (TypeError, ValueError, ArithmeticError, RecursionError):
            continue
    if best_size <= 16:
        try:
            cand = sp.simplify(best)
            csize = formula_size(cand)
            if csize < best_size:
                best = cand
        except (TypeError, ValueError, ArithmeticError, RecursionError):
            pass
    return best


def compact_expression(
    expr: sp.Expr,
    names: Sequence[str] = (),
    positive_names: Sequence[str] = (),
) -> sp.Expr:
    """Fast algebraic compaction (positive-domain power simplification, factor_terms, cancel)."""
    name_tuple = tuple(names) if names else tuple(sorted(str(s) for s in expr.free_symbols))
    pos_tuple = tuple(sorted(set(positive_names)))
    return _compact_cached(str(expr), name_tuple, pos_tuple)


def skeleton(text: str, names: Sequence[str] | None = None) -> str:
    """Structural form with every floating-point constant replaced by a placeholder."""
    try:
        locals_map = {n: sp.Symbol(n) for n in names} if names else None
        expr = sp.sympify(text, locals=locals_map)
        return str(expr.replace(lambda e: e.is_Float, lambda e: sp.Symbol("c")))
    except (sp.SympifyError, TypeError, ValueError, SyntaxError):
        return text


@functools.lru_cache(maxsize=4096)
def _compile_cached(text: str, names: tuple[str, ...]) -> Callable[[np.ndarray], np.ndarray]:
    symbols = [sp.Symbol(n) for n in names]
    expr = sp.sympify(text, locals=dict(zip(names, symbols, strict=True)))
    fn = sp.lambdify(symbols, expr, "numpy")

    def evaluate(X: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            raw = fn(*X.T)
            arr = np.asarray(raw, dtype=complex) * np.ones(len(X))
        if arr.shape != (len(X),):
            return np.full(len(X), np.nan)
        out: np.ndarray = np.where(np.isfinite(arr.real) & (np.abs(arr.imag) < 1e-12), arr.real, np.nan)
        return out

    return evaluate


def evaluate_expression(expr: sp.Expr | str, names: Sequence[str], X: np.ndarray) -> np.ndarray | None:
    """Real finite evaluations of ``expr`` on ``X``, or None if evaluation fails."""
    try:
        fn = _compile_cached(str(expr), tuple(names))
        vals = fn(X)
        return vals
    except (sp.SympifyError, TypeError, ValueError, ArithmeticError, NameError, SyntaxError):
        return None


def relative_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Root-mean-square error normalized by target RMS; None if any prediction is non-finite."""
    if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        return None
    denom = max(float(np.sqrt(np.mean(y_true ** 2))), 1e-300)
    err = float(np.sqrt(np.mean((y_pred - y_true) ** 2)) / denom)
    return err if math.isfinite(err) else None


def _wider_sample(
    law_text: str,
    names: Sequence[str],
    ranges: Sequence[tuple[float, float]],
    *,
    seed: int,
    draws: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Sample usable wider-range points where ``law_text`` itself is finite and bounded."""
    try:
        fn = _compile_cached(law_text, tuple(names))
        X_wide = wider_rows.wide_rows(ranges, fn, seed=seed, draws=draws)
    except (ValueError, TypeError, ArithmeticError, sp.SympifyError):
        return None, None
    if X_wide is None or len(X_wide) < MIN_WIDE_ROWS:
        return None, None
    ref_wide = fn(X_wide)
    if not np.all(np.isfinite(ref_wide)):
        return None, None
    return X_wide, ref_wide


def wider_r2_against(ref_wide: np.ndarray, rival_wide: np.ndarray | None) -> float | None:
    """R^2 of ``rival_wide`` relative to ``ref_wide``; None if non-finite or constant ref."""
    if rival_wide is None or rival_wide.shape != ref_wide.shape or not np.all(np.isfinite(rival_wide)):
        return None
    r2 = wider_rows.r_squared(ref_wide, rival_wide)
    return None if r2 is None else float(r2)


def _disagrees_beyond(ref_wide: np.ndarray, rival_wide: np.ndarray | None, accuracy_r2: float) -> tuple[bool, float | None]:
    r2 = wider_r2_against(ref_wide, rival_wide)
    if r2 is None:
        return True, None
    return r2 < accuracy_r2, r2


def _fmt_expr(expr: sp.Expr) -> str:
    return str(expr)


# ---------------------------------------------------------------------------
# Pillar 2: Vocabulary-free GSVD parameter-perturbation certificate
# ---------------------------------------------------------------------------


def _has_pole_in_wide(expr: sp.Expr, names: Sequence[str], X_wide: np.ndarray) -> bool:
    """True when ``expr`` approaches a pole or sqrt/log domain boundary on ``X_wide``."""
    try:
        _, den = sp.fraction(sp.together(expr))
    except (TypeError, ValueError, ArithmeticError, RecursionError):
        return False
    if den.free_symbols:
        den_vals = evaluate_expression(den, names, X_wide)
        if den_vals is None:
            return True
        finite = den_vals[np.isfinite(den_vals)]
        if finite.size == 0:
            return True
        d_min = float(np.min(finite))
        d_max = float(np.max(finite))
        if d_min <= 0.0 <= d_max:
            return True
        scale = max(abs(d_min), abs(d_max))
        if scale > 0.0 and float(np.min(np.abs(finite))) < 0.10 * scale:
            return True
    # Also guard sqrt / log arguments approaching zero on X_wide (domain-boundary jitter)
    for node in expr.atoms(sp.Pow, sp.log):
        if isinstance(node, sp.log):
            arg = node.args[0]
        elif isinstance(node, sp.Pow) and node.exp.is_number and float(node.exp) > 0.0 and not node.exp.is_integer:
            arg = node.base
        else:
            continue
        if not arg.free_symbols:
            continue
        arg_vals = evaluate_expression(arg, names, X_wide)
        if arg_vals is None:
            return True
        finite_a = arg_vals[np.isfinite(arg_vals)]
        if finite_a.size == 0:
            return True
        a_min = float(np.min(finite_a))
        a_max = float(np.max(finite_a))
        a_scale = max(abs(a_min), abs(a_max))
        if a_min <= 0.0 or (a_scale > 0.0 and a_min < 0.05 * a_scale):
            return True
    return False


def _paired_indistinguishable(
    y: np.ndarray,
    base_pred: np.ndarray,
    rival_pred: np.ndarray,
    alpha: float,
) -> bool:
    """One-sided paired squared-residual t-test: True unless ``y`` rejects ``rival_pred`` as strictly worse."""
    diff = (y - rival_pred) ** 2 - (y - base_pred) ** 2
    mean_d = float(np.mean(diff))
    if mean_d <= 0.0:
        return True
    n = len(diff)
    if n < 3:
        return True
    sd = float(np.std(diff, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return False
    t_stat = mean_d / (sd / math.sqrt(n))
    t_crit = float(stats.t.ppf(1.0 - alpha, df=n - 1))
    return bool(t_stat <= t_crit)


def _parameter_perturbation_check(
    expr: sp.Expr,
    names: Sequence[str],
    X: np.ndarray,
    y: np.ndarray,
    X_wide: np.ndarray,
    ref_wide: np.ndarray,
    base_error: float,
    law_size: int,
    cfg: CertifierConfig,
) -> tuple[float | None, RivalWitness | None]:
    """Find a parameter vector within ``expr``'s 1-alpha F-confidence ellipsoid that diverges on ``X_wide``."""
    if base_error <= cfg.error_floor:
        return None, None
    if _has_pole_in_wide(expr, names, X_wide):
        return None, None
    constants = sorted(expr.atoms(sp.Float), key=lambda atom: (float(atom), str(atom)))
    p = len(constants)
    if p == 0 or p > MAX_PERTURB_PARAMS:
        return None, None
    n = len(y)
    df = max(n - p, 1)
    symbols = [sp.Symbol(nm) for nm in names]
    holders = [sp.Symbol(f"__c{k}") for k in range(p)]
    subs_to_holder = dict(zip(constants, holders, strict=True))
    subs_to_val = dict(zip(holders, constants, strict=True))
    parametric = expr.xreplace(subs_to_holder)

    # Evaluate Jacobian columns on X and X_wide
    j_in_cols: list[np.ndarray] = []
    j_wide_cols: list[np.ndarray] = []
    active_indices: list[int] = []
    for k, holder in enumerate(holders):
        try:
            deriv = sp.diff(parametric, holder).xreplace(subs_to_val)
            fn_d = sp.lambdify(symbols, deriv, "numpy")
            with np.errstate(all="ignore"):
                col_in = np.asarray(fn_d(*X.T), dtype=float) * np.ones(n)
                col_w = np.asarray(fn_d(*X_wide.T), dtype=float) * np.ones(len(X_wide))
        except (TypeError, ValueError, ArithmeticError, NameError, RecursionError):
            continue
        if np.all(np.isfinite(col_in)) and np.all(np.isfinite(col_w)):
            j_in_cols.append(col_in)
            j_wide_cols.append(col_w)
            active_indices.append(k)

    if not active_indices:
        return None, None

    J_in = np.column_stack(j_in_cols)
    J_wide = np.column_stack(j_wide_cols)
    p_eff = len(active_indices)
    # Scale columns to improve conditioning
    col_scale = np.maximum(np.linalg.norm(J_in, axis=0), 1e-12)
    Jn = J_in / col_scale[None, :]
    Jw = J_wide / col_scale[None, :]

    try:
        _, s_in, vt_in = np.linalg.svd(Jn, full_matrices=False)
    except np.linalg.LinAlgError:
        return None, None
    if len(s_in) == 0 or s_in[0] <= 0.0:
        return None, None

    tol = 1e-10 * s_in[0]
    keep = s_in > tol
    if not np.any(keep):
        return None, None

    # Whitened map: dtheta_scaled = V_keep @ diag(1/s_keep) @ z has ||Jn @ dtheta_scaled||_2 = ||z||_2
    transform = (vt_in[keep].T / s_in[keep][None, :])  # (p_eff, r)
    M = Jw @ transform  # (m, r)
    try:
        _, s_ext, vt_ext = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        return None, None
    if len(s_ext) == 0:
        return None, None

    # Normalized amplification: RMS_wide(df) / RMS_in(df)
    kappa = float(s_ext[0] * math.sqrt(n / max(len(X_wide), 1)))

    # Exact F-confidence ellipsoid budget on SSE
    base_pred = evaluate_expression(expr, names, X)
    if base_pred is None or not np.all(np.isfinite(base_pred)):
        return kappa, None
    sse0 = float(np.sum((y - base_pred) ** 2))
    if sse0 <= 0.0:
        return kappa, None
    sigma2 = sse0 / df
    f_crit = float(stats.f.ppf(1.0 - cfg.perturbation_alpha, p_eff, df))
    delta_sse_max = p_eff * f_crit * sigma2
    sse_limit = sse0 + delta_sse_max
    step_radius = math.sqrt(max(delta_sse_max, 0.0))

    # Compile parametric expression once for fast nonlinear verification
    try:
        fn_param = sp.lambdify([*symbols, *holders], parametric, "numpy")
    except (TypeError, ValueError, SyntaxError):
        return kappa, None
    theta0 = np.array([float(c) for c in constants], dtype=float)

    def eval_theta(theta: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
        with np.errstate(all="ignore"):
            try:
                raw = fn_param(*pts.T, *theta)
                arr = np.asarray(raw, dtype=complex) * np.ones(len(pts))
            except (TypeError, ValueError, ArithmeticError):
                return None
        if arr.shape != (len(pts),):
            return None
        if not np.all(np.isfinite(arr.real)) or np.any(np.abs(arr.imag) > 1e-12):
            return None
        out: np.ndarray = arr.real
        return out

    # Test top 2 amplification directions, both signs, with exact nonlinear verification
    best_witness: RivalWitness | None = None
    n_dirs = min(2, vt_ext.shape[0])
    for d_idx in range(n_dirs):
        z_dir = vt_ext[d_idx]
        dtheta_act = (transform @ z_dir) / col_scale
        dtheta_full: np.ndarray = np.zeros(p, dtype=float)
        for pos, orig_idx in enumerate(active_indices):
            dtheta_full[orig_idx] = dtheta_act[pos]

        for sign in (1.0, -1.0):
            # Backtrack if nonlinear curvature violates the exact F-ellipsoid SSE limit
            scale = step_radius
            accepted_theta: np.ndarray | None = None
            accepted_err: float | None = None
            for _ in range(7):
                cand_theta = theta0 + sign * scale * dtheta_full
                pred_in = eval_theta(cand_theta, X)
                if pred_in is not None:
                    sse_new = float(np.sum((y - pred_in) ** 2))
                    if sse_new <= sse_limit * (1.0 + 1e-9):
                        err_new = relative_rmse(y, pred_in)
                        if err_new is not None:
                            accepted_theta = cand_theta
                            accepted_err = err_new
                            break
                scale *= 0.5
            if accepted_theta is None or accepted_err is None:
                continue
            pred_wide = eval_theta(accepted_theta, X_wide)
            disagrees, r2_w = _disagrees_beyond(ref_wide, pred_wide, cfg.accuracy_r2)
            if disagrees:
                pert_expr = parametric.xreplace(
                    {h: sp.Float(float(v)) for h, v in zip(holders, accepted_theta, strict=True)}
                )
                witness = RivalWitness(
                    formula=_fmt_expr(pert_expr),
                    source="parameter_perturbation",
                    family=f"gsvd_ellipsoid_dir{d_idx}",
                    size=law_size,
                    table_error=accepted_err,
                    wider_r2=r2_w,
                    error_ratio=accepted_err / max(base_error, cfg.error_floor),
                )
                if best_witness is None or (
                    (witness.wider_r2 if witness.wider_r2 is not None else -1e9)
                    < (best_witness.wider_r2 if best_witness.wider_r2 is not None else -1e9)
                ):
                    best_witness = witness

    return kappa, best_witness


# ---------------------------------------------------------------------------
# Pillar 3: Active adversarial symbolic rival synthesis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SynthCandidate:
    expr: sp.Expr
    family: str
    fit_sse: float


def _linear_fit(design: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Weighted least squares returning (coef, unweighted_residual_sse)."""
    if weights is not None:
        A = design * weights[:, None]
        b = target * weights
    else:
        A = design
        b = target
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        return np.zeros(design.shape[1]), float("inf")
    try:
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return np.zeros(design.shape[1]), float("inf")
    if not np.all(np.isfinite(coef)):
        return np.zeros(design.shape[1]), float("inf")
    resid = b - A @ coef
    sse = float(np.sum(resid ** 2))
    return coef, sse if math.isfinite(sse) else float("inf")


def _synthesize_1d_bank(
    x: np.ndarray,
    y_target: np.ndarray,
    sym: sp.Symbol,
    *,
    weight: np.ndarray | None = None,
    max_size: int = 20,
    vocabulary: str = FAIR_VOCABULARY,
    max_nfev: int = 35,
) -> list[_SynthCandidate]:
    """Synthesize compact 1D adversarial rivals across diverse asymptotic families.

    If ``weight`` is provided (e.g. a multiplicative cofactor ``B(x_{-j})``), the fit directly
    minimizes ``||weight * g(x) - y_target||_2^2`` (passing ``y_target / weight`` as the
    regression response with row weights ``weight`` is avoided; instead we multiply the design
    columns by ``weight`` directly, avoiding division by zero!).
    """
    out: list[_SynthCandidate] = []
    n = len(x)
    if n < 5 or max_size < 3:
        return out

    # Note: if weight w is given, we want to minimize ||w * g(x) - y_raw||^2.
    # For _linear_fit(design, y_eff, w), A = design * w[:, None], b = y_eff * w.
    # So we directly form A_w = design * w[:, None] and solve lstsq(A_w, y_target) instead!
    w = np.ones(n, dtype=float) if weight is None else np.asarray(weight, dtype=float)
    y_raw = np.asarray(y_target, dtype=float)
    # Safe weighted solver minimizing ||(design @ c) * w - y_raw||^2
    def w_fit(design: np.ndarray) -> tuple[np.ndarray, float]:
        A = design * w[:, None]
        if not np.all(np.isfinite(A)):
            return np.zeros(design.shape[1]), float("inf")
        try:
            coef, *_ = np.linalg.lstsq(A, y_raw, rcond=None)
        except np.linalg.LinAlgError:
            return np.zeros(design.shape[1]), float("inf")
        if not np.all(np.isfinite(coef)):
            return np.zeros(design.shape[1]), float("inf")
        resid = y_raw - A @ coef
        sse = float(np.sum(resid ** 2))
        return coef, sse if math.isfinite(sse) else float("inf")

    def add(expr: sp.Expr, family: str, sse: float) -> None:
        if math.isfinite(sse) and formula_size(expr) <= max_size:
            out.append(_SynthCandidate(expr, family, sse))

    x_min, x_max = float(np.min(x)), float(np.max(x))
    x_span = max(x_max - x_min, 1e-6)
    ones: np.ndarray = np.ones(n, dtype=float)

    # 1. Polynomials (degree 1, 2, 3)
    for deg in (1, 2, 3):
        cols: list[np.ndarray] = [x ** k for k in range(deg + 1)]
        coef, sse = w_fit(np.column_stack(cols))
        expr = sp.Add(*[sp.Float(float(c)) * (sym ** k) for k, c in enumerate(coef)])
        add(expr, f"poly{deg}", sse)

    # 2. Fixed fractional / inverse powers: c0 + c1*x**p and c1*x**p
    pos_x = x_min > 0.0
    powers: list[tuple[str, float, sp.Expr]] = [
        ("inv", -1.0, 1 / sym),
        ("inv2", -2.0, 1 / (sym ** 2)),
    ]
    if pos_x:
        powers += [
            ("sqrt", 0.5, sp.sqrt(sym)),
            ("inv_sqrt", -0.5, 1 / sp.sqrt(sym)),
            ("pow_3_2", 1.5, sym ** sp.Rational(3, 2)),
        ]
    for pname, pval, pterm in powers:
        with np.errstate(all="ignore"):
            col = x ** pval
        if not np.all(np.isfinite(col)):
            continue
        c1, sse1 = w_fit(col[:, None])
        add(sp.Float(float(c1[0])) * pterm, f"power_{pname}_0", sse1)
        c2, sse2 = w_fit(np.column_stack([ones, col]))
        add(sp.Float(float(c2[0])) + sp.Float(float(c2[1])) * pterm, f"power_{pname}", sse2)

    # Helper for 1D VarPro directly minimizing ||w * (design @ c) - y_raw||^2
    def varpro_direct(
        basis_fn: Callable[[np.ndarray, np.ndarray], np.ndarray | None],
        grid: Sequence[np.ndarray],
        bounds: tuple[np.ndarray, np.ndarray],
        with_intercept: bool,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        best_sse = float("inf")
        best_p: np.ndarray | None = None
        best_c: np.ndarray | None = None
        for p in grid:
            phi = basis_fn(x, p)
            if phi is None or not np.all(np.isfinite(phi)):
                continue
            design = np.column_stack([ones, phi]) if with_intercept else phi[:, None]
            coef, sse = w_fit(design)
            if sse < best_sse:
                best_sse, best_p, best_c = sse, p.copy(), coef.copy()
        if best_p is None or best_c is None:
            return None
        low_b, high_b = bounds
        p0 = np.clip(best_p, low_b + 1e-7, high_b - 1e-7)

        def rfn(p: np.ndarray) -> np.ndarray:
            phi = basis_fn(x, p)
            if phi is None or not np.all(np.isfinite(phi)):
                return np.full(n, 1e6)
            design = np.column_stack([ones, phi]) if with_intercept else phi[:, None]
            coef, _ = w_fit(design)
            r = w * (design @ coef) - y_raw
            res_v: np.ndarray = np.where(np.isfinite(r), r, 1e6)
            return res_v

        try:
            res = optimize.least_squares(rfn, p0, bounds=(low_b, high_b), max_nfev=max_nfev)
            phi_o = basis_fn(x, res.x)
            if phi_o is not None and np.all(np.isfinite(phi_o)):
                design = np.column_stack([ones, phi_o]) if with_intercept else phi_o[:, None]
                c_o, sse_o = w_fit(design)
                if sse_o < best_sse:
                    best_sse, best_p, best_c = sse_o, res.x, c_o
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            pass
        return best_c, best_p, best_sse

    # 3. Padé [1/1]: c0 + c1 / (x + c2)  (algebraically identical to (a + b*x)/(1 + c*x), smaller size!)
    # Includes both positive shifts (saturation x/(c+x)) and negative shifts (far pole 1/(c - x) or low pole).
    # Keep poles safely outside [x_min, x_max].
    def _inv_shift(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
        denom = xv + p[0]
        if np.any(np.abs(denom) < 1e-4 * x_span):
            return None
        inv: np.ndarray = 1.0 / denom
        return inv

    pos_shifts = [np.array([s]) for s in (-0.7 * x_min if x_min > 0 else 0.05, 0.1, 0.5, 1.5, 4.0, 10.0) if s > -x_min + 0.05 * x_span]
    for intercept in (False, True):
        if pos_shifts:
            got = varpro_direct(_inv_shift, pos_shifts, (np.array([-x_min + 0.02 * x_span]), np.array([50.0 * x_span])), intercept)
            if got is not None:
                c, p, sse = got
                expr = (sp.Float(float(c[0])) + sp.Float(float(c[1])) / (sym + sp.Float(float(p[0])))) if intercept else (sp.Float(float(c[0])) / (sym + sp.Float(float(p[0]))))
                add(expr, "pade11_pos" + ("_i" if intercept else ""), sse)
        # Branch 3b: far pole above x_max (denom = p[0] - x, p[0] > x_max)
        far_shifts = [np.array([-x_max - d]) for d in (0.2 * x_span, 0.5 * x_span, 1.2 * x_span, 3.0 * x_span)]
        got_far = varpro_direct(_inv_shift, far_shifts, (np.array([-x_max - 40.0 * x_span]), np.array([-x_max - 0.05 * x_span])), intercept)
        if got_far is not None:
            c, p, sse = got_far
            expr = (sp.Float(float(c[0])) + sp.Float(float(c[1])) / (sym + sp.Float(float(p[0])))) if intercept else (sp.Float(float(c[0])) / (sym + sp.Float(float(p[0]))))
            add(expr, "pade11_far" + ("_i" if intercept else ""), sse)

    # 3c. Padé [2/1]: c0 + c1*x + c2/(x + c3)
    if max_size >= 10:
        for branch_name, shifts, bounds in (
            ("pade21_pos", pos_shifts, (np.array([-x_min + 0.02 * x_span]), np.array([50.0 * x_span]))),
            ("pade21_far", [np.array([-x_max - d]) for d in (0.3 * x_span, 1.0 * x_span, 2.5 * x_span)],
             (np.array([-x_max - 40.0 * x_span]), np.array([-x_max - 0.05 * x_span]))),
        ):
            if not shifts:
                continue
            best_s = float("inf")
            best_res: tuple[np.ndarray, np.ndarray] | None = None
            for p in shifts:
                phi = _inv_shift(x, p)
                if phi is None:
                    continue
                c, sse = w_fit(np.column_stack([ones, x, phi]))
                if sse < best_s:
                    best_s, best_res = sse, (c, p)
            if best_res is not None:
                _, p0 = best_res
                p0_clamped = np.clip(p0, bounds[0] + 1e-6, bounds[1] - 1e-6)

                def _r21(pv: np.ndarray) -> np.ndarray:
                    ph = _inv_shift(x, pv)
                    if ph is None:
                        return np.full(n, 1e6)
                    des = np.column_stack([ones, x, ph])
                    cc, _ = w_fit(des)
                    res_v: np.ndarray = w * (des @ cc) - y_raw
                    return res_v

                try:
                    res = optimize.least_squares(_r21, p0_clamped, bounds=bounds, max_nfev=max_nfev)
                    ph_o = _inv_shift(x, res.x)
                    if ph_o is not None:
                        c_o, sse_o = w_fit(np.column_stack([ones, x, ph_o]))
                        if sse_o < best_s:
                            best_s, best_res = sse_o, (c_o, res.x)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    pass
                c_f, p_f = best_res
                expr = sp.Float(float(c_f[0])) + sp.Float(float(c_f[1])) * sym + sp.Float(float(c_f[2])) / (sym + sp.Float(float(p_f[0])))
                add(expr, branch_name, best_s)

    # 4. Exponential decay / growth: c0 + c1*exp(c2*x) and c1*exp(c2*x)
    exp_grid = [np.array([k / x_span]) for k in (-6.0, -3.0, -1.5, -0.7, -0.3, 0.3, 0.8, 1.8)]

    def _exp_basis(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
        arg = np.clip(p[0] * xv, -60.0, 60.0)
        res: np.ndarray = np.exp(arg)
        return res

    for intercept in (False, True):
        got = varpro_direct(_exp_basis, exp_grid, (np.array([-15.0 / x_span]), np.array([6.0 / x_span])), intercept)
        if got is not None:
            c, p, sse = got
            term = sp.exp(sp.Float(float(p[0])) * sym)
            expr = (sp.Float(float(c[0])) + sp.Float(float(c[1])) * term) if intercept else (sp.Float(float(c[0])) * term)
            add(expr, "exp" + ("_i" if intercept else ""), sse)

    # 5. Late peak (Gamma): c1*x*exp(-c2*x) and c0 + c1*x*exp(-c2*x)
    peak_grid = [np.array([k / x_max]) for k in (0.25, 0.5, 0.8, 1.1, 1.6, 2.5)] if x_max > 0 else [np.array([0.2]), np.array([0.5])]

    def _peak_basis(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
        res: np.ndarray = xv * np.exp(np.clip(-p[0] * xv, -60.0, 60.0))
        return res

    for intercept in (False, True):
        got = varpro_direct(_peak_basis, peak_grid, (np.array([0.02 / max(x_span, 1.0)]), np.array([10.0 / x_span])), intercept)
        if got is not None:
            c, p, sse = got
            term = sym * sp.exp(-sp.Float(float(p[0])) * sym)
            expr = (sp.Float(float(c[0])) + sp.Float(float(c[1])) * term) if intercept else (sp.Float(float(c[0])) * term)
            add(expr, "late_peak" + ("_i" if intercept else ""), sse)

    # 6. Logistic saturation (fair vocabulary using exp!): c0 + c1 / (1 + exp(-c2*(x - c3)))
    # Equivalent to tanh saturation while staying 100% inside PySR's fair vocabulary!
    logi_grid = [
        np.array([k / x_span, x_min + frac * x_span])
        for k in (1.2, 2.5, 5.0)
        for frac in (0.3, 0.7, 1.1, 1.5)
    ]

    def _logistic_basis(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
        z = np.clip(-p[0] * (xv - p[1]), -60.0, 60.0)
        res: np.ndarray = 1.0 / (1.0 + np.exp(z))
        return res

    logi_bounds = (
        np.array([0.15 / x_span, x_min - 1.0 * x_span]),
        np.array([12.0 / x_span, x_max + 2.0 * x_span]),
    )
    for intercept in (False, True):
        got = varpro_direct(_logistic_basis, logi_grid, logi_bounds, intercept)
        if got is not None:
            c, p, sse = got
            term = 1 / (1 + sp.exp(-sp.Float(float(p[0])) * (sym - sp.Float(float(p[1])))))
            expr = (sp.Float(float(c[0])) + sp.Float(float(c[1])) * term) if intercept else (sp.Float(float(c[0])) * term)
            add(expr, "logistic" + ("_i" if intercept else ""), sse)

    # 6b. Complex-pole Padé [0/2] (Lorentzian peak/saturation, size 9, purely rational, pole-free on R):
    # c0 + c1 / (a + (x - d)**2) with a > 0; complements real-pole Padé [1/1] and catches late peaks &
    # algebraic-tail saturations (arctan, rational hills) strictly inside fair vocabulary.
    def _lorentz_basis(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
        a_val = max(float(p[0]), 1e-6)
        u = xv - p[1]
        res: np.ndarray = 1.0 / (a_val + u * u)
        return res

    lor_grid = [
        np.array([(k * x_span) ** 2, x_min + frac * x_span])
        for k in (0.25, 0.6)
        for frac in (0.3, 0.8, 1.3, 1.8)
    ]
    lor_bounds = (
        np.array([(0.05 * x_span) ** 2, x_min - 1.5 * x_span]),
        np.array([(4.0 * x_span) ** 2, x_max + 2.5 * x_span]),
    )
    if max_size >= 9:
        got_lor = varpro_direct(_lorentz_basis, lor_grid, lor_bounds, True)
        if got_lor is not None:
            c, p, sse = got_lor
            term = 1 / (sp.Float(float(p[0])) + (sym - sp.Float(float(p[1]))) ** 2)
            add(sp.Float(float(c[0])) + sp.Float(float(c[1])) * term, "pade02_lorentz_i", sse)

    # 7. Shifted logarithm: c0 + c1*log(x + c2) and c1*log(x + c2)
    # Covers both log(1 + a*x) and low-log log(x - c) with singularity below x_min!
    log_shifts = [np.array([s]) for s in (-0.85 * x_min if x_min > 0 else 0.05, -0.4 * x_min if x_min > 0 else 0.2, 0.2, 1.0, 3.0) if s > -x_min + 0.02 * x_span]

    def _log_basis(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
        arg = xv + p[0]
        if np.any(arg <= 1e-6):
            return None
        res: np.ndarray = np.log(arg)
        return res

    if log_shifts:
        for intercept in (False, True):
            got = varpro_direct(_log_basis, log_shifts, (np.array([-x_min + 0.01 * x_span]), np.array([25.0 * x_span])), intercept)
            if got is not None:
                c, p, sse = got
                term = sp.log(sym + sp.Float(float(p[0])))
                expr = (sp.Float(float(c[0])) + sp.Float(float(c[1])) * term) if intercept else (sp.Float(float(c[0])) * term)
                add(expr, "shifted_log" + ("_i" if intercept else ""), sse)

    # 8. Shifted square root: c0 + c1*sqrt(x + c2)
    def _sqrt_basis(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
        arg = xv + p[0]
        if np.any(arg <= 1e-6):
            return None
        res: np.ndarray = np.sqrt(arg)
        return res

    if log_shifts:
        for intercept in (False, True):
            got = varpro_direct(_sqrt_basis, log_shifts, (np.array([-x_min + 0.01 * x_span]), np.array([25.0 * x_span])), intercept)
            if got is not None:
                c, p, sse = got
                term = sp.sqrt(sym + sp.Float(float(p[0])))
                expr = (sp.Float(float(c[0])) + sp.Float(float(c[1])) * term) if intercept else (sp.Float(float(c[0])) * term)
                add(expr, "shifted_sqrt" + ("_i" if intercept else ""), sse)

    # 9. Slow wave: c0 + a*sin(w*x + phi) (solved linearly in sin(w*x), cos(w*x)!)
    freq_grid = [k / x_span for k in (0.6, 1.1, 1.8, 2.8, 4.2, 6.0)]
    for intercept in (False, True):
        best_s = float("inf")
        best_sin: tuple[float, float, float, float] | None = None
        for freq in freq_grid:
            s_col, c_col = np.sin(freq * x), np.cos(freq * x)
            design = np.column_stack([ones, s_col, c_col]) if intercept else np.column_stack([s_col, c_col])
            coef, sse = w_fit(design)
            if sse < best_s:
                best_s = sse
                c0 = float(coef[0]) if intercept else 0.0
                a_s, a_c = (float(coef[1]), float(coef[2])) if intercept else (float(coef[0]), float(coef[1]))
                amp = math.hypot(a_s, a_c)
                phase = math.atan2(a_c, a_s)
                best_sin = (c0, amp, freq, phase)
        if best_sin is not None:
            c0, amp, freq0, phi0 = best_sin

            def _rsin(pv: np.ndarray, _intercept: bool = intercept) -> np.ndarray:
                sc, cc = np.sin(pv[0] * x), np.cos(pv[0] * x)
                des = np.column_stack([ones, sc, cc]) if _intercept else np.column_stack([sc, cc])
                cf, _ = w_fit(des)
                res_v: np.ndarray = w * (des @ cf) - y_raw
                return res_v

            try:
                res = optimize.least_squares(
                    _rsin,
                    np.array([freq0]),
                    bounds=(np.array([0.15 / x_span]), np.array([10.0 / x_span])),
                    max_nfev=max_nfev,
                )
                f_opt = float(res.x[0])
                sc, cc = np.sin(f_opt * x), np.cos(f_opt * x)
                des = np.column_stack([ones, sc, cc]) if intercept else np.column_stack([sc, cc])
                cf, sse_o = w_fit(des)
                if sse_o < best_s:
                    best_s = sse_o
                    c0 = float(cf[0]) if intercept else 0.0
                    a_s, a_c = (float(cf[1]), float(cf[2])) if intercept else (float(cf[0]), float(cf[1]))
                    amp = math.hypot(a_s, a_c)
                    phi0 = math.atan2(a_c, a_s)
                    freq0 = f_opt
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                pass
            term = sp.Float(amp) * sp.sin(sp.Float(freq0) * sym + sp.Float(phi0))
            expr = (sp.Float(c0) + term) if intercept else term
            add(expr, "slow_sin" + ("_i" if intercept else ""), best_s)

    # 10. Optional extended vocabulary (rival-only probes, never reported as laws)
    if vocabulary == EXTENDED_VOCABULARY:
        def _tanh_basis(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
            res: np.ndarray = np.tanh(np.clip(p[0] * (xv - p[1]), -40.0, 40.0))
            return res

        def _atan_basis(xv: np.ndarray, p: np.ndarray) -> np.ndarray | None:
            res: np.ndarray = np.arctan(p[0] * (xv - p[1]))
            return res

        ext_bounds = (
            np.array([0.1 / x_span, x_min - 1.0 * x_span]),
            np.array([8.0 / x_span, x_max + 2.0 * x_span]),
        )
        for fam_name, fn_b, sp_fn in (("tanh", _tanh_basis, sp.tanh), ("atan", _atan_basis, sp.atan)):
            for intercept in (False, True):
                got = varpro_direct(fn_b, logi_grid, ext_bounds, intercept)
                if got is not None:
                    c, p, sse = got
                    term = sp_fn(sp.Float(float(p[0])) * (sym - sp.Float(float(p[1]))))
                    expr = (sp.Float(float(c[0])) + sp.Float(float(c[1])) * term) if intercept else (sp.Float(float(c[0])) * term)
                    add(expr, fam_name + ("_i" if intercept else ""), sse)

    return out


def _extract_common_cofactor(expr: sp.Expr, target_sym: sp.Symbol) -> sp.Expr | None:
    """If ``expr`` factors as ``A(target_sym) * B(other_syms)`` with nontrivial ``B``, return ``B``."""
    # First check direct Mul factors
    try:
        factored = sp.factor_terms(expr)
    except (TypeError, ValueError, ArithmeticError):
        factored = expr
    if isinstance(factored, sp.Mul):
        other_parts = [arg for arg in factored.args if target_sym not in arg.free_symbols and arg.free_symbols]
        if other_parts:
            return sp.Mul(*other_parts)

    # Fallback: strip numeric coefficients from additive terms and take symbolic common factors
    try:
        expanded = sp.expand(expr)
    except (TypeError, ValueError, ArithmeticError):
        return None
    terms = list(sp.Add.make_args(expanded))
    if len(terms) < 2:
        return None
    per_term_other: list[list[sp.Expr]] = []
    for term in terms:
        factors = [f for f in sp.Mul.make_args(term) if not f.is_Number and target_sym not in f.free_symbols]
        if not factors:
            return None
        per_term_other.append(factors)
    common = set(per_term_other[0])
    for flist in per_term_other[1:]:
        common &= set(flist)
    if not common:
        return None
    return sp.Mul(*sorted(common, key=str))


def _synthesize_adversarial_rivals(
    expr: sp.Expr,
    names: Sequence[str],
    X: np.ndarray,
    y: np.ndarray,
    max_size: int,
    cfg: CertifierConfig,
) -> list[tuple[str, str, str]]:
    """Synthesize (formula_text, source, family) rivals tailored to ``(expr, X, y)``."""
    d = X.shape[1]
    symbols = [sp.Symbol(nm) for nm in names]
    rivals: list[tuple[str, str, str]] = []

    # 1D direct synthesis
    if d == 1:
        for cand in _synthesize_1d_bank(
            X[:, 0], y, symbols[0], max_size=max_size, vocabulary=cfg.vocabulary, max_nfev=cfg.max_polish_nfev
        ):
            rivals.append((_fmt_expr(cand.expr), "standalone_synthesis", cand.family))
        return rivals

    # Multi-input Pillar 3B: AST-guided multiplicative common-factor swap
    for j, sym in enumerate(symbols):
        cofactor = _extract_common_cofactor(expr, sym)
        if cofactor is not None and cofactor.free_symbols:
            cof_vals = evaluate_expression(cofactor, names, X)
            if cof_vals is not None and np.all(np.isfinite(cof_vals)) and float(np.max(np.abs(cof_vals))) > 1e-12:
                cof_size = formula_size(cofactor)
                budget = max_size - cof_size - 1
                if budget >= 3:
                    bank = _synthesize_1d_bank(
                        X[:, j], y, sym, weight=cof_vals, max_size=budget,
                        vocabulary=cfg.vocabulary, max_nfev=cfg.max_polish_nfev,
                    )
                    for cand in bank:
                        combined = cand.expr * cofactor
                        if formula_size(combined) <= max_size:
                            rivals.append((_fmt_expr(combined), "ast_factor_swap", f"mul_{names[j]}_{cand.family}"))

    # Multi-input Pillar 3B: AST-guided univariate additive-group swap
    try:
        expanded = sp.expand(expr)
        terms = list(sp.Add.make_args(expanded))
    except (TypeError, ValueError, ArithmeticError):
        terms = []

    if len(terms) >= 2:
        for j, sym in enumerate(symbols):
            uni_terms = [t for t in terms if t.free_symbols == {sym}]
            rest_terms = [t for t in terms if t not in uni_terms]
            if not uni_terms or not rest_terms:
                continue
            rest_expr = sp.Add(*rest_terms)
            rest_vals = evaluate_expression(rest_expr, names, X)
            if rest_vals is None or not np.all(np.isfinite(rest_vals)):
                continue
            rest_size = formula_size(rest_expr)
            budget = max_size - rest_size - 1
            if budget < 3:
                continue
            residual_y = y - rest_vals
            bank = _synthesize_1d_bank(
                X[:, j], residual_y, sym, max_size=budget,
                vocabulary=cfg.vocabulary, max_nfev=cfg.max_polish_nfev,
            )
            for cand in bank:
                combined = cand.expr + rest_expr
                if formula_size(combined) <= max_size:
                    rivals.append((_fmt_expr(combined), "ast_additive_swap", f"add_{names[j]}_{cand.family}"))

    # Multi-input Pillar 3C: Standalone compact multi-D rivals (linear rational + additive backfit)
    ones: np.ndarray = np.ones(len(X), dtype=float)
    # 3C-1: Multivariate [1/1] rational: (c0 + sum a_j x_j) / (1 + sum b_j x_j)
    # Linearized: c0 + sum a_j x_j - sum b_j (x_j * y) ≈ y
    if max_size >= 4 * d + 3:
        A_lin = np.column_stack([ones, X, -(X * y[:, None])])
        coef_r, _ = _linear_fit(A_lin, y)
        if np.all(np.isfinite(coef_r)):
            a0 = float(coef_r[0])
            a_vec = coef_r[1: 1 + d]
            b_vec = coef_r[1 + d:]
            denom_vals = 1.0 + X @ b_vec
            if np.all(np.abs(denom_vals) > 1e-3):
                num_expr = sp.Add(sp.Float(a0), *[sp.Float(float(a_vec[k])) * symbols[k] for k in range(d)])
                den_expr = sp.Add(sp.Integer(1), *[sp.Float(float(b_vec[k])) * symbols[k] for k in range(d)])
                rat_expr = num_expr / den_expr
                if formula_size(rat_expr) <= max_size:
                    rivals.append((_fmt_expr(rat_expr), "standalone_synthesis", "multid_pade11"))

    # 3C-2: Compact additive backfit (for d <= 3): start from linear fit, replace each coordinate's
    # residual with top compact 1D adversary forms
    if d <= 3 and max_size >= 6:
        lin_coef, _ = _linear_fit(np.column_stack([ones, X]), y)
        if np.all(np.isfinite(lin_coef)):
            # Pick best non-polynomial 1D shape per coordinate on linear-partial residual
            best_parts: list[sp.Expr] = [sp.Float(float(lin_coef[k + 1])) * symbols[k] for k in range(d)]
            intercept_val = float(lin_coef[0])
            coord_cands: list[list[_SynthCandidate]] = []
            per_budget = max(4, (max_size - 2) // d)
            for j, sym in enumerate(symbols):
                other_pred = intercept_val + sum(float(lin_coef[k + 1]) * X[:, k] for k in range(d) if k != j)
                bank = _synthesize_1d_bank(
                    X[:, j], y - other_pred, sym, max_size=per_budget + 3,
                    vocabulary=cfg.vocabulary, max_nfev=20,
                )
                bank.sort(key=lambda item: item.fit_sse)
                coord_cands.append(bank[:3])
            # Combine top-1 per coordinate (additive rival) and single-coordinate upgrades
            for j in range(d):
                for cand in coord_cands[j]:
                    parts = [cand.expr if k == j else best_parts[k] for k in range(d)]
                    combined = sp.Add(*parts)
                    if formula_size(combined) <= max_size:
                        rivals.append((_fmt_expr(combined), "standalone_synthesis", f"add_upgrade_{names[j]}_{cand.family}"))
            if all(coord_cands):
                top_sum = sp.Add(*[coord_cands[k][0].expr for k in range(d)])
                if formula_size(top_sum) <= max_size:
                    rivals.append((_fmt_expr(top_sum), "standalone_synthesis", "add_backfit_top"))

    return rivals


# ---------------------------------------------------------------------------
# Main certification entry point
# ---------------------------------------------------------------------------


def certify_identifiability(
    law: str,
    names: Sequence[str],
    X: np.ndarray,
    y: np.ndarray,
    *,
    candidates: Sequence[Mapping[str, Any] | str] = (),
    ranges: Sequence[tuple[float, float]] | None = None,
    config: CertifierConfig | None = None,
    law_size_override: int | None = None,
    table_error_override: float | None = None,
) -> IdentifiabilityCertificate:
    """Certify whether ``law`` is uniquely identifiable beyond the observed table ``(X, y)``.

    Returns an :class:`IdentifiabilityCertificate`. ``certified=True`` means only that no
    parsimonious, in-sample-indistinguishable rival disagreeing on the sampled wider range was
    found by the enabled checks. It is not a uniqueness theorem or independent validation.
    ``certified=False`` means either a constructive rival refuted the formula or the evidence
    was insufficient; inspect ``status`` to distinguish those cases.
    """
    cfg = config or CertifierConfig()
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if len(names) != X_arr.shape[1]:
        raise ValueError(f"names length ({len(names)}) != X columns ({X_arr.shape[1]})")
    if X_arr.shape[0] == 0 or y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(f"X rows ({X_arr.shape[0]}) and y length ({y_arr.shape[0]}) must match and be non-empty")

    try:
        expr = parse_expression(law, names)
    except (sp.SympifyError, TypeError, ValueError, SyntaxError):
        return IdentifiabilityCertificate(
            law=law, certified=False, reason="could not parse reported law",
            law_size=int(law_size_override or 0), effective_law_size=int(law_size_override or 0),
            table_error=float("inf"),
            status=ABSTAINED_INSUFFICIENT_EVIDENCE,
        )
    dom_ranges = (
        list(ranges)
        if ranges is not None
        else [(float(np.min(X_arr[:, j])), float(np.max(X_arr[:, j]))) for j in range(X_arr.shape[1])]
    )
    pos_names = tuple(nm for nm, (lo, _) in zip(names, dom_ranges, strict=True) if lo > 0.0)
    raw_size = int(law_size_override) if law_size_override is not None else formula_size(expr)
    compact = compact_expression(expr, names, pos_names) if cfg.enable_pool_simplify else expr
    eff_size = min(raw_size, formula_size(compact))

    base_pred = evaluate_expression(expr, names, X_arr)
    if table_error_override is not None and math.isfinite(table_error_override):
        base_error = float(table_error_override)
    else:
        err = None if base_pred is None else relative_rmse(y_arr, base_pred)
        if err is None:
            return IdentifiabilityCertificate(
                law=law, certified=False, reason="reported law is not finite on the table",
                law_size=raw_size, effective_law_size=eff_size, table_error=float("inf"),
            )
        base_error = err

    X_wide, ref_wide = _wider_sample(law, names, dom_ranges, seed=cfg.wide_seed, draws=cfg.wide_draws)
    if X_wide is None or ref_wide is None:
        return IdentifiabilityCertificate(
            law=law,
            certified=False,
            reason=(
                "abstained: insufficient finite wider-domain rows to evaluate extrapolation rivals; "
                f"at least {MIN_WIDE_ROWS} usable rows are required"
            ),
            law_size=raw_size,
            effective_law_size=eff_size,
            table_error=base_error,
            status=ABSTAINED_INSUFFICIENT_EVIDENCE,
        )

    law_skel = skeleton(law, names)
    compact_skel = skeleton(_fmt_expr(compact), names)
    refuting: list[RivalWitness] = []
    tested = 0

    def _check_rival(
        cand_text: str,
        source: str,
        family: str,
        slack: float,
        *,
        cand_size: int | None = None,
        cand_err: float | None = None,
        allow_simplify: bool = False,
        apply_paired_test: bool = False,
    ) -> None:
        nonlocal tested
        if not cand_text:
            return
        max_allowed_err = max(base_error * (1.0 + slack), cfg.error_floor)
        if cand_err is not None and (not math.isfinite(cand_err) or cand_err > max_allowed_err):
            return
        try:
            c_expr = parse_expression(cand_text, names)
        except (sp.SympifyError, TypeError, ValueError, SyntaxError):
            return
        size_val = int(cand_size) if cand_size is not None else formula_size(c_expr)
        needs_simplify = allow_simplify and size_val > eff_size + cfg.size_margin
        if not needs_simplify and size_val > eff_size + cfg.size_margin:
            return
        if not needs_simplify:
            c_skel = skeleton(cand_text, names)
            if c_skel in (law_skel, compact_skel):
                return
        pred_in: np.ndarray | None = None
        err_val = cand_err
        if err_val is None or apply_paired_test:
            pred_in = evaluate_expression(c_expr, names, X_arr)
            if err_val is None:
                err_val = None if pred_in is None else relative_rmse(y_arr, pred_in)
        if err_val is None or err_val > max_allowed_err:
            return
        if (
            apply_paired_test
            and cfg.use_paired_test
            and base_error > cfg.error_floor
            and base_pred is not None
            and pred_in is not None
            and np.all(np.isfinite(base_pred))
            and np.all(np.isfinite(pred_in))
            and not _paired_indistinguishable(y_arr, base_pred, pred_in, cfg.paired_alpha)
        ):
            return
        pred_wide = evaluate_expression(c_expr, names, X_wide)
        disagrees, r2_w = _disagrees_beyond(ref_wide, pred_wide, cfg.accuracy_r2)
        if not disagrees:
            if not needs_simplify:
                tested += 1
            return
        if needs_simplify:
            c_comp = compact_expression(c_expr, names, pos_names)
            c_comp_size = formula_size(c_comp)
            if c_comp_size < size_val:
                c_expr = c_comp
                size_val = c_comp_size
                cand_text = _fmt_expr(c_expr)
            if size_val > eff_size + cfg.size_margin:
                return
            c_skel = skeleton(cand_text, names)
            if c_skel in (law_skel, compact_skel):
                return
        tested += 1
        refuting.append(
            RivalWitness(
                formula=cand_text,
                source=source,
                family=family,
                size=size_val,
                table_error=float(err_val),
                wider_r2=r2_w,
                error_ratio=float(err_val) / max(base_error, cfg.error_floor),
            )
        )

    # Pillar 1: Candidate pool (with optional simplification of bloated rivals)
    if cfg.enable_pool:
        for item in candidates:
            if isinstance(item, str):
                _check_rival(item, "pool", "candidate", cfg.pool_slack, allow_simplify=cfg.enable_pool_simplify)
            else:
                text = str(item.get("law") or "")
                c_size = item.get("size")
                c_err = item.get("table_error")
                src = str(item.get("source") or "pool")
                _check_rival(
                    text, src, "candidate", cfg.pool_slack,
                    cand_size=int(c_size) if c_size is not None else None,
                    cand_err=float(c_err) if c_err is not None else None,
                    allow_simplify=cfg.enable_pool_simplify,
                )

    # Pillar 2: Vocabulary-free GSVD parameter-perturbation certificate
    extrap_cond: float | None = None
    if cfg.enable_perturbation:
        extrap_cond, pert_witness = _parameter_perturbation_check(
            compact, names, X_arr, y_arr, X_wide, ref_wide, base_error, eff_size, cfg
        )
        if extrap_cond is not None:
            tested += 1
        if pert_witness is not None:
            refuting.append(pert_witness)

    # Pillar 3: Active adversarial symbolic rival synthesis
    if cfg.enable_synthesis and not refuting:
        synthesized = _synthesize_adversarial_rivals(
            compact, names, X_arr, y_arr, eff_size + cfg.size_margin, cfg
        )
        seen_text: set[str] = set()
        for r_text, r_source, r_family in synthesized:
            if r_text in seen_text:
                continue
            seen_text.add(r_text)
            _check_rival(
                r_text, r_source, r_family, cfg.synthesis_slack, allow_simplify=False, apply_paired_test=True
            )

    if refuting:
        # Prefer the rival with lowest table error ratio, breaking ties by lowest size
        best = min(refuting, key=lambda w: (w.error_ratio, w.size))
        r2_desc = "non-finite" if best.wider_r2 is None else f"{best.wider_r2:.4f}"
        reason = (
            f"withheld: {best.source} ({best.family}, size {best.size} <= {eff_size}) fits within "
            f"{best.error_ratio:.2f}x table error ({best.table_error:.4g} vs {base_error:.4g}) "
            f"but disagrees beyond the table (wider R^2={r2_desc} < {cfg.accuracy_r2})"
        )
        return IdentifiabilityCertificate(
            law=law,
            certified=False,
            reason=reason,
            law_size=raw_size,
            effective_law_size=eff_size,
            table_error=base_error,
            extrapolation_condition=extrap_cond,
            witness=best,
            rivals_tested=tested,
            refuting_rivals=tuple(refuting),
            status=REFUTED_BY_CONSTRUCTIVE_RIVAL,
        )

    if tested == 0:
        return IdentifiabilityCertificate(
            law=law,
            certified=False,
            reason=(
                "abstained: no enabled identifiability pillar completed an eligible comparison; "
                "absence of a tested rival is not evidence of uniqueness"
            ),
            law_size=raw_size,
            effective_law_size=eff_size,
            table_error=base_error,
            extrapolation_condition=extrap_cond,
            witness=None,
            rivals_tested=0,
            refuting_rivals=(),
            status=ABSTAINED_INSUFFICIENT_EVIDENCE,
        )

    return IdentifiabilityCertificate(
        law=law,
        certified=True,
        reason="no parsimonious in-sample-indistinguishable rival disagrees beyond the table",
        law_size=raw_size,
        effective_law_size=eff_size,
        table_error=base_error,
        extrapolation_condition=extrap_cond,
        witness=None,
        rivals_tested=tested,
        refuting_rivals=(),
        status=NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE,
    )
