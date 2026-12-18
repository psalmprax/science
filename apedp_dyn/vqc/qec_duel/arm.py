"""APEDP-side template/random-search arm for the QEC discovery duel.

This is an experimental proposer, not a change to an APEDP default. It uses
APEDP's existing CSS-code representation to construct the same two
asymmetric repetition-product orientations as the independent challenger.
For every trial it samples a code-to-site bijection and scores the candidate
with exact code-capacity maximum-likelihood decoding.

The output is only a candidate. The benchmark evaluator independently
reconstructs the CSS code, checks its parameters and recomputes its logical
failure probability.
"""
from __future__ import annotations

import random
import time
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from apedp_dyn.vqc.fault_tolerant_prep import CssCode


def _rank(rows: Sequence[int], n: int) -> int:
    pivots: dict[int, int] = {}
    for raw in rows:
        value = int(raw)
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return len(pivots)


def _rowspace(rows: Sequence[int]) -> frozenset[int]:
    result = {0}
    for row in rows:
        result |= {item ^ int(row) for item in tuple(result)}
    return frozenset(result)


def build_product_code(a: int, b: int) -> CssCode:
    """APEDP representation of the asymmetric repetition-product CSS code."""
    if a < 3 or b < 3 or a % 2 == 0 or b % 2 == 0:
        raise ValueError("a and b must be odd integers >= 3")
    first = (1 << a) - 1
    hx = tuple(first | (first << (row * a)) for row in range(1, b))
    hz = tuple(
        (1 << (row * a + col)) | (1 << (row * a + col + 1))
        for row in range(b)
        for col in range(a - 1)
    )
    code = CssCode(
        name=f"asymmetric-repetition-product-{a}x{b}",
        n=a * b,
        hx=hx,
        hz=hz,
    )
    if code.n - _rank(code.hx, code.n) - _rank(code.hz, code.n) != 1:
        raise ValueError("the APEDP arm constructed a code with k != 1")
    return code


@lru_cache(maxsize=64)
def _sector_structure(
    n: int, checks: tuple[int, ...], stabilizers: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    count = 1 << n
    syndromes: np.ndarray = np.zeros(count, dtype=np.uint32)
    for check_index, check in enumerate(checks):
        parity: np.ndarray = np.fromiter(
            (((int(error) & check).bit_count() & 1) for error in range(count)),
            dtype=np.uint8,
            count=count,
        )
        syndromes |= parity.astype(np.uint32) << check_index
    stabilizer_space = _rowspace(stabilizers)
    representatives: dict[int, int] = {}
    logical_class: np.ndarray = np.zeros(count, dtype=np.uint8)
    for error, raw_syndrome in enumerate(syndromes):
        syndrome = int(raw_syndrome)
        representative = representatives.get(syndrome)
        if representative is None:
            representatives[syndrome] = error
        else:
            logical_class[error] = 0 if (error ^ representative) in stabilizer_space else 1
    n_syndromes = 1 << len(checks)
    bits = (
        (np.arange(count, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1
    ).astype(bool)
    return syndromes, logical_class, n_syndromes, bits


def _sector_failure(
    n: int,
    checks: tuple[int, ...],
    stabilizers: tuple[int, ...],
    rates: Sequence[float],
) -> float:
    p: np.ndarray = np.asarray(rates, dtype=float)
    if p.shape != (n,) or not np.all(np.isfinite(p)):
        raise ValueError("one finite probability is required per code qubit")
    if np.any(p < 0.0) or np.any(p >= 0.5):
        raise ValueError("error probabilities must be in [0, 0.5)")
    syndromes, logical_class, n_syndromes, bits = _sector_structure(
        n, checks, stabilizers
    )
    probability = np.prod(np.where(bits, p[None, :], 1.0 - p[None, :]), axis=1)
    buckets = np.bincount(
        syndromes.astype(np.int64) * 2 + logical_class.astype(np.int64),
        weights=probability,
        minlength=2 * n_syndromes,
    ).reshape(n_syndromes, 2)
    return float(np.minimum(buckets[:, 0], buckets[:, 1]).sum())


def score_candidate(
    code: CssCode,
    code_to_site: Sequence[int],
    p_x_by_site: Sequence[float],
    p_z_by_site: Sequence[float],
) -> float:
    permutation = tuple(int(site) for site in code_to_site)
    if len(permutation) != code.n or sorted(permutation) != list(range(code.n)):
        raise ValueError("code_to_site must be a permutation")
    px_site: np.ndarray = np.asarray(p_x_by_site, dtype=float)
    pz_site: np.ndarray = np.asarray(p_z_by_site, dtype=float)
    if px_site.shape != (code.n,) or pz_site.shape != (code.n,):
        raise ValueError("noise profiles must contain n rates")
    px = px_site[list(permutation)]
    pz = pz_site[list(permutation)]
    logical_x = _sector_failure(code.n, code.hz, code.hx, px.tolist())
    logical_z = _sector_failure(code.n, code.hx, code.hz, pz.tolist())
    return logical_x + logical_z - logical_x * logical_z


def search(
    p_x_by_site: Sequence[float],
    p_z_by_site: Sequence[float],
    *,
    budget: int = 128,
    seed: int = 21,
) -> dict[str, Any]:
    """Randomized baseline in APEDP's explicit product-code template family."""
    if len(p_x_by_site) != 15 or len(p_z_by_site) != 15:
        raise ValueError("the first experiment is fixed to 15 physical sites")
    if budget < 2:
        raise ValueError("budget must be at least two")
    started = time.perf_counter()
    rng = random.Random(seed)
    orientations = [(3, 5), (5, 3)]
    best: tuple[float, dict[str, Any]] | None = None

    for evaluation in range(budget):
        a, b = orientations[evaluation % len(orientations)]
        code = build_product_code(a, b)
        permutation = list(range(code.n))
        rng.shuffle(permutation)
        score = score_candidate(code, permutation, p_x_by_site, p_z_by_site)
        candidate: dict[str, Any] = {
            "schema_version": 1,
            "family": code.name,
            "a": a,
            "b": b,
            "n": code.n,
            "k": 1,
            "hx": list(code.hx),
            "hz": list(code.hz),
            "code_to_site": permutation,
            "search_method": "apedp-template-conditioned-random",
            "internal_logical_failure": score,
        }
        if best is None or score < best[0]:
            best = (score, candidate)

    assert best is not None
    return {
        "engine": "apedp-template-arm",
        "budget": budget,
        "candidate_evaluations": budget,
        "proposal_evaluations": budget,
        "search_wall_seconds": time.perf_counter() - started,
        "seed": seed,
        "candidate": best[1],
        "scope": {
            "code_family": "asymmetric repetition-product CSS",
            "physical_qubits": 15,
            "noise_model": "independent site-dependent X and Z Pauli errors",
            "syndrome_model": "perfect code-capacity syndrome",
            "search_space": "two fixed product-code templates with random site assignments",
        },
    }
