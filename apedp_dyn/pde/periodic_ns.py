"""Manufactured smooth periodic incompressible PDE discovery/verification.

This scope is deliberately restricted to two analytic, globally regular
families on [0,2π]^3, five equally spaced sampled times, positive viscosity,
zero forcing and float64 observations. No general PDE or singularity claim.
Discovery identifies viscosity within a fixed, declared NS operator family;
it does not identify an unrestricted symbolic law. The declared oracle is
used only to validate observations/estimate discretization errors, not fit ν.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real
from typing import Literal

import numpy as np
import sympy as sp

Family = Literal["taylor_green", "abc_beltrami"]
SCOPE = "smooth_manufactured_periodic_incompressible_ns_v1"


def _finite_real(x: object) -> bool:
    return (
        isinstance(x, (Real, np.integer, np.floating))
        and not isinstance(x, (bool, np.bool_))
        and math.isfinite(float(x))
    )


@dataclass(frozen=True)
class PeriodicNsObservation:
    """Independent manufactured-case declaration, velocity and pressure samples.

    Velocity shape (5,3,n,n,n); pressure shape (5,n,n,n). Pressure gauge
    constants may differ at each time. Reference ν belongs to the oracle,
    never to the fitted coefficients. Use `manufacture_periodic_ns` for controls.
    """

    family: Family
    wave: int
    amplitudes: tuple[float, float, float]
    reference_viscosity: float
    center_time: float
    dt: float
    velocity: np.ndarray
    pressure: np.ndarray
    domain: str = "periodic_2pi_3d"
    forcing: str = "zero"

    def __post_init__(self) -> None:
        if self.family not in ("taylor_green", "abc_beltrami"):
            raise ValueError("unsupported analytic family")
        if self.domain != "periodic_2pi_3d" or self.forcing != "zero":
            raise ValueError("only zero-forcing 2π-periodic manufactured fields admitted")
        if not isinstance(self.amplitudes, tuple) or len(self.amplitudes) != 3:
            raise ValueError("exactly three amplitude slots required")
        values = (self.reference_viscosity, self.center_time, self.dt, *self.amplitudes)
        if not all(_finite_real(v) for v in values):
            raise ValueError("finite numeric oracle parameters required")
        if self.reference_viscosity <= 0 or self.dt <= 0 or self.center_time < 2 * self.dt:
            raise ValueError("positive viscosity, timestep and nonnegative sample times required")
        if self.family == "taylor_green" and self.amplitudes[1:] != (0.0, 0.0):
            raise ValueError("Taylor-Green uses only first amplitude")
        if not any(self.amplitudes):
            raise ValueError("zero velocity cannot identify viscosity")
        # Bounds prevent unbounded memory/work, not scientific significance thresholds.
        if not isinstance(self.velocity, np.ndarray) or not isinstance(self.pressure, np.ndarray):
            raise TypeError("explicit numpy observations required")
        if self.velocity.ndim != 5:
            raise ValueError("velocity shape (5,3,n,n,n) required")
        n = self.velocity.shape[-1]
        if self.velocity.shape != (5, 3, n, n, n) or self.pressure.shape != (5, n, n, n):
            raise ValueError("velocity and pressure shapes differ from declared periodic grid")
        if not 12 <= n <= 64 or type(self.wave) is not int or not 1 <= self.wave <= n // 6:
            raise ValueError("grid/wave out of finite, alias-controlled scope")
        if self.velocity.dtype != np.dtype(np.float64) or self.pressure.dtype != np.dtype(
            np.float64
        ):
            raise ValueError("float64 real observations required")
        for name in ("velocity", "pressure"):
            arr = np.array(getattr(self, name), dtype=np.float64, copy=True, order="C")
            if not np.isfinite(arr).all():
                raise ValueError("non-finite observation")
            # Immutable backing bytes prevents ordinary post-admission mutation.
            sealed = np.frombuffer(arr.tobytes(), dtype=np.float64).reshape(arr.shape)
            object.__setattr__(self, name, sealed)


@dataclass(frozen=True)
class PeriodicNsCandidate:
    viscosity: float
    training_velocity_hashes: tuple[str, ...]
    advection: float = 1.0
    pressure: float = 1.0
    scope: str = SCOPE

    @property
    def formula(self) -> str:
        return (
            f"u_t + {self.advection:.17g}(u·∇)u + {self.pressure:.17g}∇p = {self.viscosity:.17g}Δu"
        )


@dataclass(frozen=True)
class PeriodicNsAdjudication:
    accepted: bool
    reason: str
    residuals: dict[str, float]
    numerical_envelopes: dict[str, float]
    scope: str = SCOPE
    viscosity_consistency_radius: float | None = None


def _reference_fields(
    family: Family,
    wave: int,
    amplitudes: tuple[float, float, float],
    n: int,
    time: float,
    nu: float,
) -> tuple[np.ndarray, np.ndarray]:
    g = 2 * np.pi * np.arange(n) / n
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    a, b, c = amplitudes
    k = wave
    if family == "taylor_green":
        w = a * np.exp(-2 * nu * k * k * time)
        u = np.stack(
            (
                w * np.sin(k * x) * np.cos(k * y),
                -w * np.cos(k * x) * np.sin(k * y),
                np.zeros_like(z),
            )
        )
        p = w * w * (np.cos(2 * k * x) + np.cos(2 * k * y)) / 4
    else:
        e = np.exp(-nu * k * k * time)
        u = e * np.stack(
            (
                a * np.sin(k * z) + c * np.cos(k * y),
                b * np.sin(k * x) + a * np.cos(k * z),
                c * np.sin(k * y) + b * np.cos(k * x),
            )
        )
        p = -np.sum(u * u, axis=0) / 2
    return np.asarray(u), np.asarray(p)


def manufacture_periodic_ns(
    family: Family,
    wave: int,
    amplitudes: tuple[float, float, float],
    n: int,
    center_time: float,
    dt: float,
    viscosity: float,
) -> PeriodicNsObservation:
    """Construct an explicit mathematical control; not a fluid design simulator."""
    if type(n) is not int or n < 12 or n > 64 or type(wave) is not int or not 1 <= wave <= n // 6:
        raise ValueError("grid/wave outside finite pilot scope")
    if (
        family not in ("taylor_green", "abc_beltrami")
        or not isinstance(amplitudes, tuple)
        or len(amplitudes) != 3
        or not all(_finite_real(v) for v in (*amplitudes, center_time, dt, viscosity))
        or not viscosity > 0
        or not dt > 0
        or center_time < 2 * dt
    ):
        raise ValueError("invalid manufactured control declaration")
    samples = [
        _reference_fields(family, wave, amplitudes, n, center_time + j * dt, viscosity)
        for j in range(-2, 3)
    ]
    return PeriodicNsObservation(
        family,
        wave,
        amplitudes,
        viscosity,
        center_time,
        dt,
        np.stack([s[0] for s in samples]),
        np.stack([s[1] for s in samples]),
    )


def _hash_velocities(data: PeriodicNsObservation) -> tuple[str, ...]:
    # Velocity alone detects identical samples even if pressure gauge or labels differ.
    return tuple(
        hashlib.sha256(np.asarray(u + 0.0, dtype="<f8").tobytes()).hexdigest()
        for u in data.velocity
    )


def _ungauge(p: np.ndarray) -> np.ndarray:
    result = np.asarray(p - np.mean(p, axis=(-3, -2, -1), keepdims=True))
    if not isinstance(result, np.ndarray):
        raise TypeError("pressure gauge must produce an array")
    return result


@lru_cache(maxsize=2)
def symbolic_identity(family: Family) -> bool:
    """Independent symbolic unit-frequency identity, generalized by scaling k."""
    x, y, z, t = sp.symbols("x y z t", real=True)
    nu = sp.symbols("nu", positive=True)
    a, b, c = sp.symbols("a b c", real=True)
    if family == "taylor_green":
        w = a * sp.exp(-2 * nu * t)
        u = sp.Matrix([w * sp.sin(x) * sp.cos(y), -w * sp.cos(x) * sp.sin(y), 0])
        p = w * w * (sp.cos(2 * x) + sp.cos(2 * y)) / 4
    elif family == "abc_beltrami":
        w = sp.exp(-nu * t)
        u = w * sp.Matrix(
            [
                a * sp.sin(z) + c * sp.cos(y),
                b * sp.sin(x) + a * sp.cos(z),
                c * sp.sin(y) + b * sp.cos(x),
            ]
        )
        p = -u.dot(u) / 2
    else:
        return False
    axes = (x, y, z)
    J = u.jacobian(axes)
    grad = sp.Matrix([sp.diff(p, q) for q in axes])
    lap_p = sum(sp.diff(p, q, 2) for q in axes)
    lap_u = sp.Matrix([sum(sp.diff(v, q, 2) for q in axes) for v in u])
    identities = [
        sp.trace(J),
        lap_p + sp.trace(J * J),
        *(u.diff(t) + J * u + grad - nu * lap_u),
    ]
    return all(sp.trigsimp(sp.simplify(v)) == 0 for v in identities)


def _spectral_terms(data: PeriodicNsObservation) -> tuple[np.ndarray, ...]:
    n = data.velocity.shape[-1]
    k = np.meshgrid(
        np.fft.fftfreq(n, 1 / n), np.fft.fftfreq(n, 1 / n), np.fft.fftfreq(n, 1 / n), indexing="ij"
    )
    k2 = sum(q * q for q in k)

    def d(f: np.ndarray, i: int) -> np.ndarray:
        result = np.asarray(np.fft.ifftn(1j * k[i] * np.fft.fftn(f)).real)
        if not isinstance(result, np.ndarray):
            raise TypeError("spectral derivative must produce an array")
        return result

    u = data.velocity[2]
    p = data.pressure[2]
    J = np.asarray([[d(u[i], j) for j in range(3)] for i in range(3)])
    lap = np.asarray([np.fft.ifftn(-k2 * np.fft.fftn(f)).real for f in u])
    grad = np.stack([d(p, i) for i in range(3)])
    adv = np.einsum("ijxyz,jxyz->ixyz", J, u)
    div = sum(J[i, i] for i in range(3))
    pp = np.fft.ifftn(-k2 * np.fft.fftn(p)).real + np.einsum("ijxyz,jixyz->xyz", J, J)
    dt5 = (data.velocity[0] - 8 * data.velocity[1] + 8 * data.velocity[3] - data.velocity[4]) / (
        12 * data.dt
    )
    return (u, J, lap, grad, np.asarray(adv), np.asarray(div), np.asarray(pp), np.asarray(dt5))


def _envelopes(data: PeriodicNsObservation, nu: float) -> dict[str, float]:
    """Scale-aware float64 replay allowances, not scientific acceptance thresholds.

    The five-point derivative has absolute truncation ≤ M5 h^4 /18 from
    the Taylor remainder and absolute stencil weights; M5 for our analytic
    modes is β^5 max|u|. Roundoff allowances grow with FFT grid/derivative
    scale and cancellation; these are conservative engineering checks, not
    interval-certified floating-point error bounds for arbitrary arrays.
    """
    n = data.velocity.shape[-1]
    velocity_max = float(np.max(np.abs(data.velocity)))
    pressure_max = float(np.max(np.abs(_ungauge(data.pressure))))
    beta = (2 if data.family == "taylor_green" else 1) * data.reference_viscosity * data.wave**2
    eps = np.finfo(np.float64).eps
    # Reject underresolution and gross cancellation; a loose numerical envelope
    # is not evidence that an operator was identified.
    if beta * data.dt > 0.01 or data.dt < math.sqrt(eps):
        raise ValueError("time derivative outside resolved control scope")
    r = 64 * eps * max(1.0, velocity_max, pressure_max) * n * n
    tr = beta**5 * velocity_max * data.dt**4 / 18
    t_roundoff = 64 * eps * max(1.0, velocity_max) / data.dt
    thresholds = {
        "observation": float(r),
        "divergence": float(r),
        "pressure_poisson": float(r * (1 + velocity_max)),
        "momentum": float(tr + t_roundoff + r * (1 + abs(nu) + velocity_max)),
        "energy": float(
            (tr + t_roundoff + r * (1 + abs(nu) + velocity_max)) * max(1.0, velocity_max) * 3
        ),
    }
    if not all(math.isfinite(v) and v > 0 for v in thresholds.values()):
        raise ValueError("nonfinite or zero numerical envelope")
    return thresholds


def _require_resolved(
    data: PeriodicNsObservation, thresholds: dict[str, float], lap: np.ndarray, grad: np.ndarray
) -> None:
    # Distinguish zero signal and the declared viscosity/pressure contributions
    # from uncertainty. Two-sided error envelopes must not overlap. This is
    # a resolution check, not a significance threshold or uniqueness theorem.
    v = float(np.max(np.abs(data.velocity)))
    diffusion = data.reference_viscosity * float(np.max(np.abs(lap)))
    pressure = float(np.max(np.abs(grad)))
    if (
        not all(math.isfinite(x) for x in (v, diffusion, pressure))
        or v <= 2 * thresholds["observation"]
        or min(diffusion, pressure) <= 2 * thresholds["momentum"]
    ):
        raise ValueError("unresolved velocity/viscosity/pressure signal; no acceptance")


def _valid_hashes(hashes: object) -> bool:
    return (
        isinstance(hashes, tuple)
        and len(hashes) == 5
        and all(type(h) is str and re.fullmatch(r"[0-9a-f]{64}", h) is not None for h in hashes)
        and len(set(hashes)) == 5
    )


def _observation_residual(data: PeriodicNsObservation) -> float:
    n = data.velocity.shape[-1]
    errs: list[float] = []
    for i in range(5):
        u, p = _reference_fields(
            data.family,
            data.wave,
            data.amplitudes,
            n,
            data.center_time + (i - 2) * data.dt,
            data.reference_viscosity,
        )
        errs.extend(
            (
                float(np.max(np.abs(u - data.velocity[i]))),
                float(np.max(np.abs(_ungauge(p) - _ungauge(data.pressure[i])))),
            )
        )
    return max(errs)


def discover_periodic_ns(data: PeriodicNsObservation) -> PeriodicNsCandidate:
    """Fit only the viscosity from development observations (fixed operator normalization)."""
    if not isinstance(data, PeriodicNsObservation):
        raise TypeError("PeriodicNsObservation required")
    # Validate that this is a manufactured development control before fitting.
    thresholds = _envelopes(data, 0.0)
    observed = _observation_residual(data)
    if not math.isfinite(observed) or observed > thresholds["observation"]:
        raise ValueError("development data disagree with declared manufactured oracle")
    _, _, lap, grad, adv, _, _, dt5 = _spectral_terms(data)
    _require_resolved(data, thresholds, lap, grad)
    hashes = _hash_velocities(data)
    if not _valid_hashes(hashes):
        raise ValueError("unresolved or duplicated development samples")
    denom = float(np.sum(lap * lap))
    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("degenerate viscosity design")
    nu = float(np.sum(lap * (dt5 + adv + grad)) / denom)
    if not math.isfinite(nu) or nu <= 0:
        raise ValueError("positive viscosity not identified")
    return PeriodicNsCandidate(nu, hashes)


def adjudicate_periodic_ns(
    candidate: PeriodicNsCandidate, holdout: PeriodicNsObservation
) -> PeriodicNsAdjudication:
    """Fail closed with independent analytic, momentum, pressure and energy checks."""

    def refuse(reason: str) -> PeriodicNsAdjudication:
        return PeriodicNsAdjudication(False, reason, {}, {})

    if not isinstance(candidate, PeriodicNsCandidate) or not isinstance(
        holdout, PeriodicNsObservation
    ):
        return refuse("explicit typed candidate and holdout required")
    if (
        candidate.scope != SCOPE
        or not all(
            _finite_real(x) for x in (candidate.viscosity, candidate.advection, candidate.pressure)
        )
        or candidate.viscosity <= 0
    ):
        return refuse("invalid candidate scope/coefficients")
    if not _valid_hashes(candidate.training_velocity_hashes):
        return refuse("missing development provenance")
    if set(candidate.training_velocity_hashes).intersection(_hash_velocities(holdout)):
        return refuse("development/holdout observation overlap")
    try:
        if not symbolic_identity(holdout.family):
            return refuse("independent symbolic oracle failed")
        thresholds = _envelopes(holdout, candidate.viscosity)
        u, J, lap, grad, adv, div, pp, dt5 = _spectral_terms(holdout)
        _require_resolved(holdout, thresholds, lap, grad)
        mom = (
            dt5 + candidate.advection * adv + candidate.pressure * grad - candidate.viscosity * lap
        )
        energy = float(np.mean(np.sum(u * dt5, axis=0))) + candidate.viscosity * float(
            np.mean(np.sum(J * J, axis=(0, 1)))
        )
        # Pressure Poisson for the *declared canonical pressure sign*, and
        # momentum explicitly using the candidate coefficients: neither can be hidden by energy.
        residuals = {
            "observation": _observation_residual(holdout),
            "divergence": float(np.max(np.abs(div))),
            "pressure_poisson": float(np.max(np.abs(pp))),
            "momentum": float(np.max(np.abs(mom))),
            "energy": abs(energy),
        }
        bad = [
            name
            for name, value in residuals.items()
            if not math.isfinite(value) or value > thresholds[name]
        ]
        if candidate.advection != 1.0 or candidate.pressure != 1.0:
            bad.append("canonical_operator_normalization")
        # With fixed unit operator coefficients, changing ν changes the
        # momentum residual by Δν times the measured Laplacian. This is a
        # finite numerical consistency radius, not a proof of identification.
        radius = (residuals["momentum"] + thresholds["momentum"]) / float(np.max(np.abs(lap)))
        if not math.isfinite(radius):
            return refuse("nonfinite viscosity consistency radius")
        return PeriodicNsAdjudication(
            not bad,
            "; ".join(bad) if bad else "bounded manufactured residual consistency passed",
            residuals,
            thresholds,
            viscosity_consistency_radius=radius,
        )
    except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return refuse(str(exc))
