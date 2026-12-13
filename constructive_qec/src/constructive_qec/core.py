"""Finite CSS-code worlds and exact code-capacity evaluation.

The first QEC universe is intentionally modest and completely decidable:
asymmetric products of two odd repetition codes, with a bijection from code
coordinates to physical sites. It is a discovery substrate, not a claim that
this family is a new quantum code.

For a product with a columns and b rows:
* X checks compare complete rows (b - 1 checks);
* Z checks compare adjacent columns within each row (b(a - 1) checks);
* k = 1, d_X = a, and d_Z = b.

The evaluator performs exact maximum-likelihood decoding by enumerating every
X-error and every Z-error pattern. Syndrome classes are split by the
stabilizer row space; the smaller posterior coset probability is the logical
failure probability. The model is code-capacity noise with perfect syndrome
information. It does not include faulty syndrome extraction, circuit faults,
leakage, or idle noise.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class CSSCode:
    name: str
    n: int
    hx: tuple[int, ...]
    hz: tuple[int, ...]
    a: int
    b: int

    @property
    def k(self) -> int:
        return self.n - gf2_rank(self.hx, self.n) - gf2_rank(self.hz, self.n)


def gf2_rank(rows: Sequence[int], n: int) -> int:
    """Rank of integer-packed binary rows over GF(2)."""
    pivots: dict[int, int] = {}
    limit = (1 << n) - 1
    for raw in rows:
        value = int(raw)
        if value < 0 or value & ~limit:
            raise ValueError("check row contains a bit outside the code length")
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return len(pivots)


def gf2_rowspace(rows: Sequence[int]) -> frozenset[int]:
    """Enumerate a small binary row space exactly."""
    result = {0}
    for raw in rows:
        row = int(raw)
        result |= {item ^ row for item in tuple(result)}
    return frozenset(result)


def build_product_code(a: int, b: int) -> CSSCode:
    """Construct the asymmetric repetition-product CSS code [[ab,1,a/b]]."""
    if a < 3 or b < 3 or a % 2 == 0 or b % 2 == 0:
        raise ValueError("a and b must be odd integers >= 3")
    n = a * b
    first_row = (1 << a) - 1
    hx = []
    for row in range(1, b):
        other_row = first_row << (row * a)
        hx.append(first_row | other_row)
    hz = []
    for row in range(b):
        offset = row * a
        for col in range(a - 1):
            hz.append((1 << (offset + col)) | (1 << (offset + col + 1)))
    code = CSSCode(
        name=f"asymmetric-repetition-product-{a}x{b}",
        n=n,
        hx=tuple(hx),
        hz=tuple(hz),
        a=a,
        b=b,
    )
    validate_css_code(code, require_one_logical=True)
    return code


def validate_css_code(code: CSSCode, *, require_one_logical: bool = True) -> dict[str, int]:
    """Check support bounds, CSS commutation, independent ranks and logical count."""
    if code.n < 1 or code.n > 18:
        raise ValueError("exact universe validation currently supports 1 <= n <= 18")
    limit = (1 << code.n) - 1
    if any(row <= 0 or row & ~limit for row in (*code.hx, *code.hz)):
        raise ValueError("CSS checks must be non-zero masks within the code length")
    for x_check in code.hx:
        for z_check in code.hz:
            if (x_check & z_check).bit_count() & 1:
                raise ValueError("CSS X/Z checks do not commute")
    rank_x = gf2_rank(code.hx, code.n)
    rank_z = gf2_rank(code.hz, code.n)
    k = code.n - rank_x - rank_z
    if k < 0 or (require_one_logical and k != 1):
        raise ValueError(f"expected exactly one logical qubit, got k={k}")
    return {"rank_x": rank_x, "rank_z": rank_z, "k": k}


@lru_cache(maxsize=64)
def _sector_structure(
    n: int,
    checks: tuple[int, ...],
    stabilizers: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Precompute syndrome and logical-coset labels for one CSS error sector."""
    if n > 18:
        raise ValueError("exact sector enumeration is limited to 18 data qubits")
    count = 1 << n
    syndromes = np.zeros(count, dtype=np.uint32)
    errors = range(count)
    for check_index, check in enumerate(checks):
        parity = np.fromiter(
            (((int(error) & check).bit_count() & 1) for error in errors),
            dtype=np.uint8,
            count=count,
        )
        syndromes |= parity.astype(np.uint32) << check_index

    stabilizer_space = gf2_rowspace(stabilizers)
    representatives: dict[int, int] = {}
    logical_class = np.zeros(count, dtype=np.uint8)
    for error, raw_syndrome in enumerate(syndromes):
        syndrome = int(raw_syndrome)
        representative = representatives.get(syndrome)
        if representative is None:
            representatives[syndrome] = error
        else:
            logical_class[error] = 0 if (error ^ representative) in stabilizer_space else 1

    n_syndromes = 1 << len(checks)
    bit_table = (
        (np.arange(count, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1
    ).astype(bool)
    return syndromes, logical_class, n_syndromes, bit_table


def _sector_failure(
    n: int,
    checks: tuple[int, ...],
    stabilizers: tuple[int, ...],
    physical_rates: Sequence[float],
) -> float:
    rates = np.asarray(physical_rates, dtype=float)
    if rates.shape != (n,) or not np.all(np.isfinite(rates)):
        raise ValueError("one finite error probability is required per code qubit")
    if np.any(rates < 0.0) or np.any(rates >= 0.5):
        raise ValueError("each independent Pauli error probability must be in [0, 0.5)")
    syndromes, logical_class, n_syndromes, bits = _sector_structure(
        n, checks, stabilizers
    )
    pattern_probability = np.prod(
        np.where(bits, rates[None, :], 1.0 - rates[None, :]), axis=1
    )
    bucket = np.bincount(
        (syndromes.astype(np.int64) * 2 + logical_class.astype(np.int64)),
        weights=pattern_probability,
        minlength=2 * n_syndromes,
    ).reshape(n_syndromes, 2)
    return float(np.minimum(bucket[:, 0], bucket[:, 1]).sum())


@lru_cache(maxsize=32)
def code_distances(code: CSSCode) -> tuple[int, int]:
    """Return exact CSS distances by exhaustive Pauli-sector enumeration."""
    validate_css_code(code)
    x_stabilizers = gf2_rowspace(code.hx)
    z_stabilizers = gf2_rowspace(code.hz)
    dx = code.n + 1
    dz = code.n + 1
    for error in range(1, 1 << code.n):
        weight = error.bit_count()
        if weight < dx and all(
            ((error & check).bit_count() & 1) == 0 for check in code.hz
        ) and error not in x_stabilizers:
            dx = weight
        if weight < dz and all(
            ((error & check).bit_count() & 1) == 0 for check in code.hx
        ) and error not in z_stabilizers:
            dz = weight
        if dx == 1 and dz == 1:
            break
    return dx, dz


def evaluate_code_capacity(
    code: CSSCode,
    code_to_site: Sequence[int],
    p_x_by_site: Sequence[float],
    p_z_by_site: Sequence[float],
) -> dict[str, float | int]:
    """Exact ML logical failure under independent, site-dependent X and Z errors.

    code_to_site[i] identifies the physical site occupied by code qubit i.
    X and Z channels are independent; their joint logical failure is the union
    probability. Syndrome extraction is ideal.
    """
    validate_css_code(code)
    permutation = tuple(int(site) for site in code_to_site)
    if len(permutation) != code.n or sorted(permutation) != list(range(code.n)):
        raise ValueError("code_to_site must be a permutation of all physical sites")
    px_site = np.asarray(p_x_by_site, dtype=float)
    pz_site = np.asarray(p_z_by_site, dtype=float)
    if px_site.shape != (code.n,) or pz_site.shape != (code.n,):
        raise ValueError("noise profiles must each contain n physical-site rates")
    px = px_site[list(permutation)]
    pz = pz_site[list(permutation)]
    logical_x = _sector_failure(code.n, code.hz, code.hx, px)
    logical_z = _sector_failure(code.n, code.hx, code.hz, pz)
    total = logical_x + logical_z - logical_x * logical_z
    dx, dz = code_distances(code)
    return {
        "logical_x_failure": logical_x,
        "logical_z_failure": logical_z,
        "logical_failure": total,
        "distance_x": dx,
        "distance_z": dz,
        "n": code.n,
        "k": code.k,
    }


def fault_witness_proxy(
    code: CSSCode,
    code_to_site: Sequence[int],
    p_x_by_site: Sequence[float],
    p_z_by_site: Sequence[float],
) -> float:
    """Cheap risk proxy from row/column majority-fault witnesses.

    This is only a search heuristic. It is never the reported logical error
    rate; finalists are scored by exact maximum-likelihood enumeration.
    """
    permutation = tuple(int(site) for site in code_to_site)
    px = [float(p_x_by_site[permutation[i]]) for i in range(code.n)]
    pz = [float(p_z_by_site[permutation[i]]) for i in range(code.n)]

    def poisson_binomial_tail(values: Sequence[float], threshold: int) -> float:
        dp = [0.0] * (len(values) + 1)
        dp[0] = 1.0
        for probability in values:
            for count in range(len(values), 0, -1):
                dp[count] = (
                    dp[count] * (1.0 - probability)
                    + dp[count - 1] * probability
                )
            dp[0] *= 1.0 - probability
        return float(sum(dp[threshold:]))

    x_risk = sum(
        poisson_binomial_tail(px[row * code.a : (row + 1) * code.a], code.a // 2 + 1)
        for row in range(code.b)
    )
    z_risk = sum(
        poisson_binomial_tail(
            [pz[row * code.a + col] for row in range(code.b)],
            code.b // 2 + 1,
        )
        for col in range(code.a)
    )
    return x_risk + z_risk
