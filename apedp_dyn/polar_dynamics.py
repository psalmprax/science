"""Amplitude/phase diagnostics and quantum Hamilton–Jacobi residuals.
Polar equations are diagnostics of the same wavefunction, not alternate
physical dynamics or a quantum-circuit speed guarantee.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def decompose(psi: ArrayLike, *, node_floor: float = 1e-14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    psi = np.asarray(psi, dtype=complex)
    r = np.abs(psi)
    active = r > node_floor
    phase = np.zeros(r.shape)
    phase[active] = np.angle(psi[active])
    return r, phase, active


def reconstruct(amplitude: ArrayLike, phase: ArrayLike) -> np.ndarray:
    value = np.asarray(np.asarray(amplitude) * np.exp(1j * np.asarray(phase)))
    if not isinstance(value, np.ndarray):
        raise TypeError("expected a NumPy array result")
    return value


def polar_residual(x: ArrayLike, t: float, psi_fn: Callable[[np.ndarray, float], np.ndarray], *, mass: float = 1.0, hbar: float = 1.0, dt: float = 1e-4, potential: Callable[[np.ndarray, float], float | np.ndarray] | None = None, node_floor: float = 1e-8) -> dict[str, float | int]:
    """1D interior Schrödinger/polar equation finite-difference residuals.
    Use phase derivatives through psi* derivatives to avoid branch wrapping.
    Nodes are marked invalid, never silently replaced by a physical force.
    """
    x = np.asarray(x, dtype=float)
    dx = float(x[1] - x[0])
    if len(x) < 5 or not np.allclose(np.diff(x), dx):
        raise ValueError("uniform grid required")
    p = np.asarray(psi_fn(x, t), dtype=complex)
    r = np.abs(p)
    rho = r * r
    pt = (psi_fn(x, t + dt) - psi_fn(x, t - dt)) / (2 * dt)
    pd = (p[2:] - p[:-2]) / (2 * dx)
    pdd = (p[2:] - 2 * p[1:-1] + p[:-2]) / dx**2
    active = (r[1:-1] > node_floor) & (r[:-2] > node_floor) & (r[2:] > node_floor)
    den = np.where(active, rho[1:-1], 1.0)
    Sx = hbar * np.imag(np.conj(p[1:-1]) * pd) / den
    St = hbar * np.imag(np.conj(p[1:-1]) * pt[1:-1]) / den
    Q = (
        -hbar
        * hbar
        / (2 * mass)
        * (r[2:] - 2 * r[1:-1] + r[:-2])
        / dx**2
        / np.where(active, r[1:-1], 1.0)
    )
    V = 0 if potential is None else potential(x[1:-1], t)
    hj = St + Sx * Sx / (2 * mass) + Q + V
    # j = hbar/m Im(psi* d_x psi); derivative on central interior only.
    j = hbar / mass * np.imag(np.conj(p[1:-1]) * pd)
    continuity = 2 * np.real(np.conj(p[2:-2]) * pt[2:-2]) + (j[2:] - j[:-2]) / (2 * dx)
    a2 = active[:-2] & active[1:-1] & active[2:]
    sch = 1j * hbar * pt[1:-1] + hbar * hbar / (2 * mass) * pdd - np.asarray(V) * p[1:-1]
    return {
        "hj_max": float(abs(hj[active]).max()),
        "continuity_max": float(abs(continuity[a2]).max()),
        "schrodinger_max": float(abs(sch[active]).max()),
        "valid": int(active.sum()),
        "excluded_nodes": int((~active).sum()),
    }
