"""Bounded civilian quantum accounting proxies, separate from decoder score."""

import itertools
from typing import TypedDict

import numpy as np


def repetition_error(p: float, channel: str = "X") -> float:
    """Exact 3-bit error syndrome toy: protects bit flips, not arbitrary noise."""
    if not 0 <= p <= 1 or channel not in ("X", "Z"):
        raise ValueError("channel")
    result = 0.0
    for e in itertools.product((0, 1), repeat=3):
        w = sum(e)
        prob = p**w * (1 - p) ** (3 - w)
        if w >= 2 if channel == "X" else w % 2:
            result += prob
    return result


class SpectralReceipt(TypedDict):
    dimension: int
    weight_sum: float
    expected_weight: float
    first_moment: float
    direct_first_moment: float
    max_residual: float


def spectral_sum_rule() -> SpectralReceipt:
    """Exact small Hermitian spectral reference, not a quantum-device run."""
    X = np.array([[0, 1], [1, 0]], float)
    Z = np.diag([1.0, -1.0])
    identity = np.eye(2)
    H = np.kron(Z, Z) + 0.7 * (np.kron(X, identity) + np.kron(identity, X))
    E, V = np.linalg.eigh(H)
    g = V[:, 0]
    observable = np.kron(Z, identity)
    weights = np.abs(V.T @ observable @ g) ** 2
    gaps = E - E[0]
    direct = float(g @ (observable @ H @ observable - E[0] * (observable @ observable)) @ g)
    return {
        "dimension": len(E),
        "weight_sum": float(weights.sum()),
        "expected_weight": float(g @ (observable @ observable) @ g),
        "first_moment": float(gaps @ weights),
        "direct_first_moment": direct,
        "max_residual": float(np.max(np.abs(H @ V - V * E))),
    }


def run() -> dict[str, object]:
    noise = []
    for p in (0.001, 0.01, 0.05, 0.1):
        a, b = repetition_error(p, "X"), repetition_error(p, "Z")
        assert (
            abs(a - (3 * p * p - 2 * p**3)) < 1e-14 and abs(b - (1 - (1 - 2 * p) ** 3) / 2) < 1e-14
        )
        noise.append(
            {
                "physical_p": p,
                "logical_X_error": a,
                "logical_Z_error": b,
                "physical_qubits_per_logical": 3,
                "perfect_syndrome_assumed": True,
                "correlated_all_three_X_error": p,
            }
        )
    s = spectral_sum_rule()
    assert (
        abs(s["weight_sum"] - s["expected_weight"]) < 1e-12
        and abs(s["first_moment"] - s["direct_first_moment"]) < 1e-12
    )
    return {
        "scope": "small analytic noise and classical spectral proxies; no full FT or DQI score",
        "repetition": noise,
        "spectral": s,
    }
