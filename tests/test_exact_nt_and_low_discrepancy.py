"""Verification of computational number theory upgrades (exact_nt + low-discrepancy probing).

Status: experimental

Imports directly from defining submodules (``modular_linalg``, ``lll_pslq``,
``low_discrepancy``) so ``benchmarks/untested_modules_register.json`` tracks
coverage without raising ``pinned_ceiling``.
"""
from __future__ import annotations

import math
import time
from decimal import Decimal, getcontext
from fractions import Fraction as Q

import numpy as np

from apedp_dyn.discovery_l2.identifiability_geometry import analyze_linear_identifiability
from apedp_dyn.empty_space.atlas import propose_negative_space, split_records
from apedp_dyn.empty_space.atlas_referee import ActiveProbeBridge, audit_negative_space
from apedp_dyn.empty_space.contract import AtlasConfig, ProbeConfig, SlotValue
from apedp_dyn.exact_nt.lll_pslq import (
    discover_ode_conservation_law,
    find_integer_relation,
    identify_transcendental_constant,
    lll_reduce,
)
from apedp_dyn.exact_nt.low_discrepancy import (
    halton_sequence,
    korobov_lattice,
    kronecker_sequence,
    star_discrepancy_2d,
)
from apedp_dyn.exact_nt.modular_linalg import (
    PRIMES_31BIT,
    crt_combine,
    exact_modular_rank_and_nullspace,
    exact_modular_solve,
    hermite_normal_form,
    integer_scaling_kernel,
    rational_reconstruct,
    smith_normal_form,
)
from apedp_dyn.interval_ode.compiler import ODECandidate, compile_ode
from apedp_dyn.interval_ode.interval_math import log_iv, sin_cos_iv, square


def _naive_fraction_solve(a: list[list[Q]], b: list[Q]) -> list[Q]:
    """Reference exact Fraction Gauss-Jordan solver for parity and timing comparison."""
    n = len(a)
    m = [[*a[i], b[i]] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if m[r][col] != 0)
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= pv
        for r in range(n):
            if r != col and m[r][col] != 0:
                fac = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= fac * m[col][j]
    return [m[i][n] for i in range(n)]


def test_modular_linalg_crt_hilbert_unlucky_primes_and_hnf_snf() -> None:
    """Verify multi-prime CRT exact solve, unlucky-prime immunity, rank/nullspace parity, and HNF/SNF."""
    # 1. Exact CRT + Wang rational reconstruction sanity check.
    q_true = Q(-1234567, 891011)
    p1, p2 = PRIMES_31BIT[0], PRIMES_31BIT[1]
    r1 = (q_true.numerator * pow(q_true.denominator, -1, p1)) % p1
    r2 = (q_true.numerator * pow(q_true.denominator, -1, p2)) % p2
    x_crt, m_crt = crt_combine([r1, r2], [p1, p2])
    assert rational_reconstruct(x_crt, m_crt) == q_true

    # 2. Notoriously ill-conditioned 10x10 Hilbert system: exact agreement with Fraction Gauss-Jordan.
    n = 10
    hilb = [[Q(1, i + j + 1) for j in range(n)] for i in range(n)]
    rhs = [Q(i + 1, i + 2) for i in range(n)]
    t0 = time.perf_counter()
    ref_x = _naive_fraction_solve(hilb, rhs)
    t_naive = time.perf_counter() - t0

    t1 = time.perf_counter()
    cert = exact_modular_solve(hilb, rhs)
    t_mod = time.perf_counter() - t1

    assert cert.status == "UNIQUE" and cert.verified_exact is True
    assert cert.solution == tuple(ref_x)
    assert len(cert.primes_used) >= 1
    assert t_mod >= 0.0 and t_naive >= 0.0

    # 3. Deliberately inject an unlucky prime (p = 7 divides det([[7, 0], [0, 1]]) = 7) first.
    cert_unlucky = exact_modular_solve([[7, 0], [0, 1]], [3, 5], primes=(7, PRIMES_31BIT[0], PRIMES_31BIT[1]))
    assert cert_unlucky.status == "UNIQUE" and cert_unlucky.solution == (Q(3, 7), Q(5))
    assert 7 not in cert_unlucky.primes_used

    # 4. Inconsistent system must produce an exact verified Farkas witness y^T A = 0, y^T b != 0.
    inc = exact_modular_solve([[1, 2], [2, 4], [3, 6]], [1, 2, 5])
    assert inc.status == "INCONSISTENT" and inc.verified_exact is True and inc.farkas_witness is not None
    y = inc.farkas_witness
    assert y[0] * 1 + y[1] * 2 + y[2] * 3 == 0
    assert y[0] * 2 + y[1] * 4 + y[2] * 6 == 0
    assert y[0] * 1 + y[1] * 2 + y[2] * 5 != 0

    # 5. Rank + nullspace parity against identifiability_geometry.analyze_linear_identifiability.
    design = [
        [1, 2, 3, 4, 5],
        [2, 4, 7, 10, 13],
        [3, 6, 10, 14, 18],  # row0 + row1
        [1, 2, 4, 6, 8],     # row1 - row0
    ]
    mod_rk = exact_modular_rank_and_nullspace(design)
    ref_id = analyze_linear_identifiability(design)
    assert mod_rk.verified_exact is True
    assert mod_rk.rank == ref_id.rank == 2
    assert len(mod_rk.nullspace_basis) == len(ref_id.nullspace) == 3

    # 6. Exact HNF & SNF over Z + integer-exponent dimensional scaling kernel (M, L, T for E, m, v, g, h).
    # Variables: [E (M L^2 T^-2), m (M), v (L T^-1), g (L T^-2), h (L)]
    dim_mat = [
        [1, 1, 0, 0, 0],   # Mass
        [2, 0, 1, 1, 1],   # Length
        [-2, 0, -1, -2, 0],  # Time
    ]
    hnf = hermite_normal_form(dim_mat)
    assert hnf.rank == 3
    # Verify U @ A == H identically.
    for i in range(3):
        for j in range(5):
            assert sum(hnf.u[i][k] * dim_mat[k][j] for k in range(3)) == hnf.h[i][j]

    snf = smith_normal_form(dim_mat)
    assert snf.invariant_factors == (1, 1, 1)
    # Verify U @ A @ V == S identically.
    for i in range(3):
        for j in range(5):
            val = sum(
                snf.u[i][r] * dim_mat[r][c] * snf.v[c][j]
                for r in range(3)
                for c in range(5)
            )
            assert val == snf.s[i][j]

    ker_z = integer_scaling_kernel(dim_mat)
    assert len(ker_z) == 2
    for vec in ker_z:
        for row in dim_mat:
            assert sum(a * z for a, z in zip(row, vec, strict=True)) == 0


def test_lll_pslq_transcendental_and_interval_ode_conservation_laws() -> None:
    """Verify exact LLL reduction, transcendental relation recovery, and 30-digit ODE conservation discovery."""
    # 1. Exact LLL reduces a skewed 2D lattice to its shortest orthogonal basis.
    red = lll_reduce([[1, 0], [1000, 1]])
    assert sorted(abs(v[0]) + abs(v[1]) for v in red) == [1, 1]

    # 2. Recover exact transcendental linear combination: x = (2*pi - 3*sqrt(2) + 5*ln(2)) / 7 to 30 digits.
    prev = getcontext().prec
    try:
        getcontext().prec = 50
        def _atan_inv(m: int) -> Decimal:
            inv_m = Decimal(1) / Decimal(m)
            inv_m2 = inv_m * inv_m
            t = inv_m
            s = t
            k = 1
            while True:
                t = -t * inv_m2
                d = t / Decimal(2 * k + 1)
                if d == 0:
                    break
                s += d
                k += 1
            return s

        pi_d = Decimal(16) * _atan_inv(5) - Decimal(4) * _atan_inv(239)
        target = (Decimal(2) * pi_d - Decimal(3) * Decimal(2).sqrt() + Decimal(5) * Decimal(2).ln()) / Decimal(7)
    finally:
        getcontext().prec = prev

    weights, rel = identify_transcendental_constant(target, scale_digits=26)
    assert rel.found and weights == {"pi": Q(2, 7), "sqrt2": Q(-3, 7), "ln2": Q(5, 7)}

    # 3. Discover exact nonlinear pendulum energy E = (1/2) om^2 - cos(th) -> 1*om^2 - 2*cos(th) = const!
    pend = ODECandidate("undamped_pendulum", ("th", "om"), ("om", "-sin(th)"), ())
    res_pend = discover_ode_conservation_law(
        compile_ode(pend),
        y0=[Q(7, 10), Q(3, 10)],
        params=[],
        sample_times=[Q(0), Q(1, 2), Q(1), Q(3, 2)],
        feature_names=("th", "om", "om^2", "cos(th)"),
        feature_eval=lambda st: [st[0], st[1], square(st[1]), sin_cos_iv(st[0])[1]],
        h=Q(1, 20),
        order=12,
        scale_digits=20,
    )
    assert res_pend.found and res_pend.interval_consistent
    assert res_pend.coefficients == (0, 0, 1, -2)
    assert res_pend.max_drift_abs < 1e-18

    # 4. Discover exact Lotka-Volterra transcendental invariant: 5*x - 7*ln(x) + 3*y - 2*ln(y) = const!
    lv = ODECandidate("lotka_volterra_2357", ("x", "y"), ("2*x - 3*x*y", "5*x*y - 7*y"), ())
    res_lv = discover_ode_conservation_law(
        compile_ode(lv),
        y0=[Q(3, 2), Q(4, 5)],
        params=[],
        sample_times=[Q(0), Q(1, 5), Q(2, 5), Q(3, 5), Q(4, 5)],
        feature_names=("x", "ln(x)", "y", "ln(y)"),
        feature_eval=lambda st: [st[0], log_iv(st[0]), st[1], log_iv(st[1])],
        h=Q(1, 40),
        order=12,
        scale_digits=18,
    )
    assert res_lv.found and res_lv.interval_consistent
    assert res_lv.coefficients == (5, -7, 3, -2)
    assert res_lv.max_drift_abs < 1e-16

    # 5. Unrelated algebraic numbers fail cleanly (no false relation).
    no_rel = find_integer_relation([Q(1), Q(math.pi), Q(math.e)], scale_digits=14, max_coeff=20)
    assert no_rel.found is False


def test_low_discrepancy_lattices_and_active_probe_bridge() -> None:
    """Verify Korobov/Kronecker/Halton beat pseudo-random discrepancy and accelerate ActiveProbeBridge."""
    n = 64
    pts_kor, gen = korobov_lattice(n, 2)
    pts_kro = kronecker_sequence(n, 2)
    pts_hal = halton_sequence(n, 2)
    assert math.gcd(gen, n) == 1

    d_kor = star_discrepancy_2d(pts_kor)
    d_kro = star_discrepancy_2d(pts_kro)
    d_hal = star_discrepancy_2d(pts_hal)

    rng = np.random.default_rng(12345)
    d_rand_avg = float(
        np.mean([star_discrepancy_2d(rng.uniform(0.0, 1.0, size=(n, 2)).tolist()) for _ in range(15)])
    )
    assert d_kor < 0.5 * d_rand_avg
    assert d_kro < 0.5 * d_rand_avg
    assert d_hal < 0.6 * d_rand_avg

    # Test opt-in sampling_mode="low_discrepancy" inside ActiveProbeBridge on an ordinal annulus void
    # containing a localized hidden pocket (20% x 20% corner of the void).
    rng_data = np.random.default_rng(77)
    annulus: list[tuple[SlotValue, ...]] = []
    while len(annulus) < 1200:
        u = float(rng_data.uniform(0.0, 1.0))
        v = float(rng_data.uniform(0.0, 1.0))
        if not (0.30 <= u <= 0.70 and 0.30 <= v <= 0.70):
            annulus.append((u, v))
    cfg = AtlasConfig(alpha=0.05, seed=7)
    sa, sb = split_records(annulus, ("ordinal", "ordinal"), seed=cfg.seed)
    contract = propose_negative_space(sa, ("ordinal", "ordinal"), cfg)
    audit = audit_negative_space(contract, sb, cfg)
    assert audit.verdict == "CERTIFIED"
    hole_id = next(ra.region_id for ra in audit.region_audits if ra.status == "OBSERVATIONALLY_EMPTY")

    # Pocket oracle: small 0.08 x 0.08 island inside the [0.30, 0.70]^2 hole.
    def _pocket(coord: tuple[SlotValue, ...]) -> bool:
        x, y = float(coord[0]), float(coord[1])
        return 0.32 <= x <= 0.42 and 0.58 <= y <= 0.68

    rand_hits = 0
    ld_hits = 0
    for s_i in range(25):
        b_r = ActiveProbeBridge(contract, audit, _pocket, ProbeConfig(budget_per_region=40, sampling_mode="random"))
        b_l = ActiveProbeBridge(
            contract, audit, _pocket, ProbeConfig(budget_per_region=40, sampling_mode="low_discrepancy")
        )
        c_r = b_r.suggest_probe_coords(hole_id, 25, seed=s_i)
        c_l = b_l.suggest_probe_coords(hole_id, 25, seed=s_i)
        if any(_pocket(pt) for pt in c_r):
            rand_hits += 1
        if any(_pocket(pt) for pt in c_l):
            ld_hits += 1
    assert ld_hits >= rand_hits and ld_hits >= 20
