"""Exact modular linear algebra (CRT + Wang rational reconstruction) and HNF/SNF.

Status: experimental

Avoids exponential numerator/denominator swell in naive ``Fraction`` Gaussian
elimination by solving over machine-word 31-bit primes ``F_p``, lifting via
Chinese Remainder Theorem (CRT), reconstructing exact rationals via the extended
Euclidean algorithm (Wang 1981), and **unconditionally verifying** every returned
solution, nullspace basis, or nonzero minor against the exact rational input.

Also provides exact integer Hermite Normal Form (HNF) and Smith Normal Form (SNF)
for integer-exponent dimensional/scaling laws over ``Z``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction as Q
from math import gcd, isqrt

# 32 verified distinct 31-bit primes below 2^31 (product > 2^990).
PRIMES_31BIT: tuple[int, ...] = (
    2147483647, 2147483629, 2147483587, 2147483579,
    2147483563, 2147483549, 2147483543, 2147483497,
    2147483489, 2147483477, 2147483423, 2147483399,
    2147483353, 2147483323, 2147483269, 2147483249,
    2147483237, 2147483179, 2147483171, 2147483137,
    2147483123, 2147483077, 2147483069, 2147483059,
    2147483053, 2147483033, 2147483029, 2147482951,
    2147482949, 2147482943, 2147482937, 2147482921,
)

NumericScalar = int | Q


def _to_q(v: NumericScalar) -> Q:
    if isinstance(v, bool) or not isinstance(v, (int, Q)):
        raise TypeError(f"expected exact int or Fraction, got {type(v).__name__}")
    return Q(v) if isinstance(v, int) else v


def _lcm(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else abs(a // gcd(a, b) * b)


def _clear_matrix_denoms(mat: Sequence[Sequence[NumericScalar]]) -> tuple[list[list[int]], list[int]]:
    if not mat or not mat[0]:
        raise ValueError("matrix must be nonempty")
    ncols = len(mat[0])
    if any(len(r) != ncols for r in mat):
        raise ValueError("ragged matrix")
    int_rows: list[list[int]] = []
    row_scales: list[int] = []
    for row in mat:
        qrow = [_to_q(v) for v in row]
        denom = 1
        for q in qrow:
            denom = _lcm(denom, q.denominator)
        int_rows.append([int(q * denom) for q in qrow])
        row_scales.append(denom)
    return int_rows, row_scales


def mod_rref(
    mat_int: Sequence[Sequence[int]],
    p: int,
) -> tuple[list[list[int]], tuple[int, ...], tuple[int, ...], int]:
    """Compute exact RREF of an integer matrix over ``F_p`` with pivot row/col tracking.

    Returns ``(rref_rows, pivot_cols, pivot_rows, minor_det_mod_p)``.
    """
    if p < 2:
        raise ValueError("prime modulus must be >= 2")
    m = len(mat_int)
    n = len(mat_int[0])
    a = [[v % p for v in row] for row in mat_int]
    row_origin = list(range(m))
    piv_cols: list[int] = []
    piv_rows: list[int] = []
    det_mod = 1
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if a[i][c] != 0:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            a[r], a[piv] = a[piv], a[r]
            row_origin[r], row_origin[piv] = row_origin[piv], row_origin[r]
            det_mod = (p - det_mod) % p
        pv = a[r][c]
        det_mod = (det_mod * pv) % p
        inv_pv = pow(pv, p - 2, p)
        row_r = a[r]
        for j in range(c, n):
            row_r[j] = (row_r[j] * inv_pv) % p
        for i in range(m):
            if i == r:
                continue
            fac = a[i][c]
            if fac:
                row_i = a[i]
                for j in range(c, n):
                    row_i[j] = (row_i[j] - fac * row_r[j]) % p
        piv_cols.append(c)
        piv_rows.append(row_origin[r])
        r += 1
    return a, tuple(piv_cols), tuple(piv_rows), (det_mod if piv_cols else 0)


def crt_combine(residues: Sequence[int], moduli: Sequence[int]) -> tuple[int, int]:
    """Combine pairwise-coprime congruences ``x == r_i (mod m_i)`` via exact CRT."""
    if not residues or len(residues) != len(moduli):
        raise ValueError("residues and moduli must be nonempty and equal length")
    x = residues[0] % moduli[0]
    m = moduli[0]
    for r_i, m_i in zip(residues[1:], moduli[1:], strict=True):
        if gcd(m, m_i) != 1:
            raise ValueError("CRT moduli must be pairwise coprime")
        t = ((r_i - x) % m_i) * pow(m % m_i, -1, m_i) % m_i
        x += m * t
        m *= m_i
    return x, m


def rational_reconstruct(a: int, m: int) -> Q | None:
    """Wang (1981) exact rational reconstruction of ``n / d == a (mod m)`` via EEA.

    Returns the unique reduced ``Fraction(n, d)`` satisfying
    ``|n| <= floor(sqrt((m - 1) / 2))`` and ``1 <= d <= floor(sqrt((m - 1) / 2))``,
    or ``None`` if no such rational exists modulo ``m``.
    """
    if m < 3:
        return None
    a_mod = a % m
    if a_mod == 0:
        return Q(0)
    bound = isqrt((m - 1) // 2)
    r0, r1 = m, a_mod
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1 = -r1
        t1 = -t1
    if t1 == 0 or t1 > bound or abs(r1) > bound or gcd(abs(r1), t1) != 1:
        return None
    if (r1 - a_mod * t1) % m != 0:
        return None
    return Q(r1, t1)


@dataclass(frozen=True)
class ModularSolveCertificate:
    """Unconditionally verified exact rational linear-system solve certificate."""

    status: str  # "UNIQUE" | "UNDERDETERMINED" | "INCONSISTENT"
    solution: tuple[Q, ...] | None
    farkas_witness: tuple[Q, ...] | None
    primes_used: tuple[int, ...]
    verified_exact: bool


def _verify_ax_eq_b(a_q: list[list[Q]], x: Sequence[Q], b_q: Sequence[Q]) -> bool:
    for row, rhs in zip(a_q, b_q, strict=True):
        total = Q(0)
        for a_ij, x_j in zip(row, x, strict=True):
            total += a_ij * x_j
        if total != rhs:
            return False
    return True


def _verify_farkas(a_q: list[list[Q]], b_q: Sequence[Q], y: Sequence[Q]) -> bool:
    ncols = len(a_q[0])
    for j in range(ncols):
        col_dot = Q(0)
        for i, y_i in enumerate(y):
            col_dot += y_i * a_q[i][j]
        if col_dot != 0:
            return False
    rhs_dot = Q(0)
    for y_i, b_i in zip(y, b_q, strict=True):
        rhs_dot += y_i * b_i
    return rhs_dot != 0


def exact_modular_solve(
    matrix: Sequence[Sequence[NumericScalar]],
    rhs: Sequence[NumericScalar],
    *,
    primes: Sequence[int] = PRIMES_31BIT,
) -> ModularSolveCertificate:
    """Solve ``A x = b`` over ``Q`` via multi-prime CRT + rational reconstruction.

    Every returned solution or inconsistency certificate is verified directly
    against the exact rational inputs ``(A, b)`` before returning.
    """
    a_int, scales = _clear_matrix_denoms(matrix)
    m = len(a_int)
    n = len(a_int[0])
    if len(rhs) != m:
        raise ValueError("rhs length mismatch")
    b_q = [_to_q(v) for v in rhs]
    a_q = [[_to_q(v) for v in row] for row in matrix]
    # Clear denominators jointly across each row of [A | b].
    aug_int: list[list[int]] = []
    for i in range(m):
        d = _lcm(scales[i], b_q[i].denominator)
        mult = d // scales[i]
        aug_int.append([v * mult for v in a_int[i]] + [int(b_q[i] * d)])

    # Incremental multi-prime CRT lift of a particular solution (free vars = 0) or Farkas witness.
    sol_res: list[list[int]] = [[] for _ in range(n)]
    used_primes: list[int] = []
    best_rank = -1
    best_piv_cols: tuple[int, ...] = ()

    for p in primes:
        rref_aug, piv_cols, _piv_rows, _det = mod_rref(aug_int, p)
        if piv_cols and piv_cols[-1] == n:
            # Candidate inconsistent system modulo p: verify via exact left-nullspace Farkas witness.
            # Solve A^T y = 0 with y^T b != 0 by computing exact nullspace of A^T.
            a_t = [[a_q[i][j] for i in range(m)] for j in range(n)]
            ns_cert = exact_modular_rank_and_nullspace(a_t, primes=primes)
            for vec in ns_cert.nullspace_basis:
                if _verify_farkas(a_q, b_q, vec):
                    return ModularSolveCertificate(
                        status="INCONSISTENT",
                        solution=None,
                        farkas_witness=vec,
                        primes_used=(p, *ns_cert.primes_used),
                        verified_exact=True,
                    )
            # Prime p was unlucky (divided a true minor denominator); continue to next prime.
            continue

        rank_p = len(piv_cols)
        if rank_p > best_rank:
            best_rank = rank_p
            best_piv_cols = piv_cols
            sol_res = [[] for _ in range(n)]
            used_primes = []
        elif piv_cols != best_piv_cols:
            # Prime p dropped rank or shifted pivot pattern (unlucky prime); skip.
            continue

        x_mod = [0] * n
        for row_idx, col_idx in enumerate(piv_cols):
            x_mod[col_idx] = rref_aug[row_idx][n]
        for j in range(n):
            sol_res[j].append(x_mod[j])
        used_primes.append(p)

        # Attempt exact Wang rational reconstruction and unconditional verification.
        cand: list[Q] = []
        ok_rec = True
        for j in range(n):
            val_crt, mod_prod = crt_combine(sol_res[j], used_primes)
            q_j = rational_reconstruct(val_crt, mod_prod)
            if q_j is None:
                ok_rec = False
                break
            cand.append(q_j)
        if ok_rec and _verify_ax_eq_b(a_q, cand, b_q):
            status = "UNIQUE" if best_rank == n else "UNDERDETERMINED"
            return ModularSolveCertificate(
                status=status,
                solution=tuple(cand),
                farkas_witness=None,
                primes_used=tuple(used_primes),
                verified_exact=True,
            )

    raise ArithmeticError("modular solve exhausted prime pool before exact rational verification")


@dataclass(frozen=True)
class ModularRankCertificate:
    """Exact rank, nonsingular minor, and nullspace certificate over ``Q``.

    Proof structure:
    - Lower bound ``rank >= r``: certified by an explicit ``r x r`` minor whose
      determinant is nonzero modulo ``minor_prime`` (hence nonzero over ``Z``).
    - Upper bound ``rank <= r``: certified by ``n - r`` reduced-echelon exact
      rational nullspace vectors ``K`` satisfying ``A K = 0`` identically.
    """

    rank: int
    n_rows: int
    n_cols: int
    pivot_rows: tuple[int, ...]
    pivot_cols: tuple[int, ...]
    nullspace_basis: tuple[tuple[Q, ...], ...]
    minor_prime: int
    minor_det_mod_p: int
    primes_used: tuple[int, ...]
    verified_exact: bool


def exact_modular_rank_and_nullspace(
    matrix: Sequence[Sequence[NumericScalar]],
    *,
    primes: Sequence[int] = PRIMES_31BIT,
) -> ModularRankCertificate:
    """Compute exact rank and reduced-echelon rational nullspace via CRT lifting."""
    a_int, _ = _clear_matrix_denoms(matrix)
    a_q = [[_to_q(v) for v in row] for row in matrix]
    m = len(a_int)
    n = len(a_int[0])

    best_rank = -1
    best_piv_cols: tuple[int, ...] = ()
    best_piv_rows: tuple[int, ...] = ()
    best_minor_prime = primes[0]
    best_minor_det = 0
    free_cols: tuple[int, ...] = ()
    # Residues of reduced nullspace entries: [free_idx][piv_idx] -> list of residues mod p.
    ns_res: list[list[list[int]]] = []
    used_primes: list[int] = []

    for p in primes:
        rref_p, piv_cols, piv_rows, det_mod = mod_rref(a_int, p)
        rank_p = len(piv_cols)
        if rank_p > best_rank:
            best_rank = rank_p
            best_piv_cols = piv_cols
            best_piv_rows = piv_rows
            best_minor_prime = p
            best_minor_det = det_mod
            piv_set = set(piv_cols)
            free_cols = tuple(j for j in range(n) if j not in piv_set)
            ns_res = [[[] for _ in range(rank_p)] for _ in range(len(free_cols))]
            used_primes = []
        elif piv_cols != best_piv_cols:
            continue

        if best_rank == n:
            # Full column rank: one good prime with det(minor) != 0 mod p certifies rank == n!
            return ModularRankCertificate(
                rank=n,
                n_rows=m,
                n_cols=n,
                pivot_rows=best_piv_rows,
                pivot_cols=best_piv_cols,
                nullspace_basis=(),
                minor_prime=best_minor_prime,
                minor_det_mod_p=best_minor_det,
                primes_used=(best_minor_prime,),
                verified_exact=True,
            )

        for fi, fc in enumerate(free_cols):
            for pi in range(best_rank):
                ns_res[fi][pi].append((-rref_p[pi][fc]) % p)
        used_primes.append(p)

        # Reconstruct exact nullspace basis and unconditionally verify A @ K == 0.
        basis: list[tuple[Q, ...]] = []
        ok_rec = True
        for fi, fc in enumerate(free_cols):
            vec = [Q(0)] * n
            vec[fc] = Q(1)
            for pi, pc in enumerate(best_piv_cols):
                val_crt, mod_prod = crt_combine(ns_res[fi][pi], used_primes)
                q_val = rational_reconstruct(val_crt, mod_prod)
                if q_val is None:
                    ok_rec = False
                    break
                vec[pc] = q_val
            if not ok_rec:
                break
            basis.append(tuple(vec))

        if not ok_rec:
            continue

        # Exact verification: A @ v == 0 for every basis vector v.
        zero_rhs = [Q(0)] * m
        if all(_verify_ax_eq_b(a_q, v, zero_rhs) for v in basis):
            return ModularRankCertificate(
                rank=best_rank,
                n_rows=m,
                n_cols=n,
                pivot_rows=best_piv_rows,
                pivot_cols=best_piv_cols,
                nullspace_basis=tuple(basis),
                minor_prime=best_minor_prime,
                minor_det_mod_p=best_minor_det,
                primes_used=tuple(used_primes),
                verified_exact=True,
            )

    raise ArithmeticError("modular rank/nullspace exhausted prime pool before exact verification")


def _xgcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm returning ``(g, s, t)`` with ``s*a + t*b = g >= 0``."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


@dataclass(frozen=True)
class HNFResult:
    """Row Hermite Normal Form ``U @ A == H`` with unimodular ``U`` over ``Z``."""

    h: tuple[tuple[int, ...], ...]
    u: tuple[tuple[int, ...], ...]
    rank: int
    pivot_cols: tuple[int, ...]


def hermite_normal_form(mat_int: Sequence[Sequence[int]]) -> HNFResult:
    """Compute exact row Hermite Normal Form ``H = U @ A`` over ``Z``."""
    if not mat_int or not mat_int[0]:
        raise ValueError("matrix must be nonempty")
    m = len(mat_int)
    n = len(mat_int[0])
    if any(len(r) != n for r in mat_int):
        raise ValueError("ragged matrix")
    for row in mat_int:
        for v in row:
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError("HNF requires exact integer entries")

    h = [list(row) for row in mat_int]
    u = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
    r = 0
    piv_cols: list[int] = []

    for c in range(n):
        if r >= m:
            break
        # Find nonzero entry at or below row r.
        nz = [i for i in range(r, m) if h[i][c] != 0]
        if not nz:
            continue
        piv = min(nz, key=lambda i: abs(h[i][c]))
        if piv != r:
            h[r], h[piv] = h[piv], h[r]
            u[r], u[piv] = u[piv], u[r]
        if h[r][c] < 0:
            h[r] = [-v for v in h[r]]
            u[r] = [-v for v in u[r]]

        # Eliminate all entries below row r via exact unimodular xgcd row steps.
        for i in range(r + 1, m):
            if h[i][c] == 0:
                continue
            a_val, b_val = h[r][c], h[i][c]
            g, s, t = _xgcd(a_val, b_val)
            a_div = a_val // g
            b_div = b_val // g
            new_r = [s * h[r][j] + t * h[i][j] for j in range(n)]
            new_i = [-b_div * h[r][j] + a_div * h[i][j] for j in range(n)]
            new_ur = [s * u[r][j] + t * u[i][j] for j in range(m)]
            new_ui = [-b_div * u[r][j] + a_div * u[i][j] for j in range(m)]
            h[r], h[i] = new_r, new_i
            u[r], u[i] = new_ur, new_ui

        if h[r][c] < 0:
            h[r] = [-v for v in h[r]]
            u[r] = [-v for v in u[r]]

        # Reduce entries strictly above row r into [0, h[r][c]).
        pv = h[r][c]
        for i in range(r):
            q = h[i][c] // pv
            if q != 0:
                for j in range(n):
                    h[i][j] -= q * h[r][j]
                for j in range(m):
                    u[i][j] -= q * u[r][j]

        piv_cols.append(c)
        r += 1

    return HNFResult(
        h=tuple(tuple(row) for row in h),
        u=tuple(tuple(row) for row in u),
        rank=r,
        pivot_cols=tuple(piv_cols),
    )


@dataclass(frozen=True)
class SNFResult:
    """Exact Smith Normal Form ``U @ A @ V == S`` with invariant factors ``s_1 | s_2 | ...``."""

    s: tuple[tuple[int, ...], ...]
    u: tuple[tuple[int, ...], ...]
    v: tuple[tuple[int, ...], ...]
    invariant_factors: tuple[int, ...]


def smith_normal_form(mat_int: Sequence[Sequence[int]]) -> SNFResult:
    """Compute exact Smith Normal Form ``S = U @ A @ V`` over ``Z``."""
    if not mat_int or not mat_int[0]:
        raise ValueError("matrix must be nonempty")
    m = len(mat_int)
    n = len(mat_int[0])
    if any(len(r) != n for r in mat_int):
        raise ValueError("ragged matrix")
    for row in mat_int:
        for val in row:
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError("SNF requires exact integer entries")

    a = [list(row) for row in mat_int]
    u = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
    v = [[1 if i == j else 0 for j in range(n)] for i in range(n)]

    k = 0
    while k < m and k < n:
        # Pick smallest nonzero entry in submatrix [k:, k:].
        best: tuple[int, int, int] | None = None
        for i in range(k, m):
            for j in range(k, n):
                val = abs(a[i][j])
                if val > 0 and (best is None or val < best[0]):
                    best = (val, i, j)
        if best is None:
            break
        _, bi, bj = best
        if bi != k:
            a[k], a[bi] = a[bi], a[k]
            u[k], u[bi] = u[bi], u[k]
        if bj != k:
            for i in range(m):
                a[i][k], a[i][bj] = a[i][bj], a[i][k]
            for i in range(n):
                v[i][k], v[i][bj] = v[i][bj], v[i][k]
        if a[k][k] < 0:
            a[k] = [-x for x in a[k]]
            u[k] = [-x for x in u[k]]

        # Iteratively clear row k and col k and ensure a[k][k] divides the remaining block.
        while True:
            changed = False
            # Clear column k below row k.
            for i in range(k + 1, m):
                if a[i][k] == 0:
                    continue
                changed = True
                if a[i][k] % a[k][k] == 0:
                    q = a[i][k] // a[k][k]
                    for j in range(k, n):
                        a[i][j] -= q * a[k][j]
                    for j in range(m):
                        u[i][j] -= q * u[k][j]
                else:
                    g, s_c, t_c = _xgcd(a[k][k], a[i][k])
                    ak_d, ai_d = a[k][k] // g, a[i][k] // g
                    nr = [s_c * a[k][j] + t_c * a[i][j] for j in range(n)]
                    ni = [-ai_d * a[k][j] + ak_d * a[i][j] for j in range(n)]
                    nur = [s_c * u[k][j] + t_c * u[i][j] for j in range(m)]
                    nui = [-ai_d * u[k][j] + ak_d * u[i][j] for j in range(m)]
                    a[k], a[i], u[k], u[i] = nr, ni, nur, nui

            # Clear row k right of col k.
            for j in range(k + 1, n):
                if a[k][j] == 0:
                    continue
                changed = True
                if a[k][j] % a[k][k] == 0:
                    q = a[k][j] // a[k][k]
                    for i in range(k, m):
                        a[i][j] -= q * a[i][k]
                    for i in range(n):
                        v[i][j] -= q * v[i][k]
                else:
                    g, s_c, t_c = _xgcd(a[k][k], a[k][j])
                    ak_d, aj_d = a[k][k] // g, a[k][j] // g
                    for i in range(m):
                        nk = s_c * a[i][k] + t_c * a[i][j]
                        nj = -aj_d * a[i][k] + ak_d * a[i][j]
                        a[i][k], a[i][j] = nk, nj
                    for i in range(n):
                        nvk = s_c * v[i][k] + t_c * v[i][j]
                        nvj = -aj_d * v[i][k] + ak_d * v[i][j]
                        v[i][k], v[i][j] = nvk, nvj

            if a[k][k] < 0:
                a[k] = [-x for x in a[k]]
                u[k] = [-x for x in u[k]]

            if changed:
                continue

            # Divisibility check: if any remaining submatrix entry is not divisible by a[k][k], add its row to row k.
            bad_row = -1
            for i in range(k + 1, m):
                for j in range(k + 1, n):
                    if a[i][j] % a[k][k] != 0:
                        bad_row = i
                        break
                if bad_row >= 0:
                    break
            if bad_row >= 0:
                for j in range(n):
                    a[k][j] += a[bad_row][j]
                for j in range(m):
                    u[k][j] += u[bad_row][j]
                continue
            break
        k += 1

    factors = tuple(a[i][i] for i in range(min(m, n)) if a[i][i] != 0)
    return SNFResult(
        s=tuple(tuple(row) for row in a),
        u=tuple(tuple(row) for row in u),
        v=tuple(tuple(row) for row in v),
        invariant_factors=factors,
    )


def integer_scaling_kernel(exponent_matrix: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    """Compute a primitive ``Z``-basis for the integer kernel ``{z in Z^n : A z = 0}`` via SNF.

    Used to extract exact dimensionless monomial / integer-exponent scaling laws
    directly over ``Z`` without fractional denominators.
    """
    snf = smith_normal_form(exponent_matrix)
    r = len(snf.invariant_factors)
    n = len(exponent_matrix[0])
    basis: list[tuple[int, ...]] = []
    for col in range(r, n):
        vec = tuple(snf.v[row][col] for row in range(n))
        basis.append(vec)
    return tuple(basis)
