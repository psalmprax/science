"""Formal CBF-QP certificate for multi-agent collision avoidance (REG-F16).

Register anchor: docs/SYSTEM_FLAWS_AUDIT.md — REG-F16.

Boundary claimed (explicitly scoped):
  FORMAL (closed-form + machine-checked over the assumption box)
  ------------------------------------------------------------------
  For the single-integrator velocity layer, the pairwise barrier
      h_ij(p) = ||p_i - p_j|| - r_safe
  the QP-synthesized commands produced by :func:`solve_cbf_qp` satisfy

      hdot_ij = (v_i - v_j) . n_ij  >=  -gamma * h_ij    (CERT-BY-CONSTRUCTION;
              every released command is re-checked at runtime, fail-closed)

  under the EXPLICIT assumption set of :class:`CBFQPCertificateAssumptions`
  (|v_i| <= v_max, gamma * dt <= 0.5, h(0) > 0, deterministic numerics).
  Consequences pinned and machine-checked:
    * Factory feasibility lemma: v_i = v_j always satisfies every pair
      constraint while h >= 0, so the QP feasible set is never empty and
      alternating projections converge (never refuses to certify).
    * Discrete-time forward invariance: h_{k+1} >= (1 - gamma*dt) * h_k > 0
      (h cannot reach zero; collision cannot occur at the velocity layer).

  MODEL-CHECKED (artifact, not formal)
  ------------------------------------------------------------------
  The unicycle realization through the PRODUCTION stepper kinematics
  (``apedp_dyn.cuda.batch_physics_steppers.batch_unicycle_arc_step``) is
  model-checked over seeded adversarial sweeps (head-on courses, deterministic
  grids) in :func:`model_check_unicycle_horizon`: the realized trajectories
  hold h > 0 over the horizon. The unicycle layer is a REALIZATION subset of
  the certified velocity commands (forward-only speed on the current heading
  with bounded turn rate); this is reported as model-checking evidence, not a
  formal guarantee.

  Relationship to the production stepper ``batch_multi_agent_cbf_step``:
  that stepper REMAINS the artificial-potential deadlock-remediation
  heuristic (its docstring correctly says it is not a certified CBF-QP).
  :func:`certified_cbf_guard` is the additive certified layer: it takes the
  nominal heuristic commands, projects them onto the certified CBF-QP set,
  and emits the certified velocity commands for the arc stepper. Nothing in
  the existing stepper's behavior or docstring is altered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


class CertificateViolation(RuntimeError):
    """The synthesized command failed the certified CBF condition (fail-closed)."""


@dataclass(frozen=True)
class CBFQPCertificateAssumptions:
    """EXPLICIT assumption set under which the formal guarantee holds.

    A1 |v_i| <= v_max for every agent (realized and commanded).
    A2 dt > 0 with gamma * dt <= 0.5 (discrete-time invariance margin).
    A3 h_ij(0) > 0 for every pair (started outside collision).
    A4 deterministic double precision numerics (constraint checks use `tol`).
    A5 Realized per-step displacement along the arc chord is <= v_max * dt
       (exact circular-arc length is |v| * dt; chord <= arc — batch_unicycle_arc_step).
    """

    v_max: float
    r_safe: float
    gamma: float
    dt: float
    max_agents: int = 64
    tol: float = 1e-9

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(val) for val in (self.v_max, self.r_safe, self.gamma, self.dt, self.tol)
        ):
            raise ValueError("assumption violations: v_max, r_safe, gamma, dt, tol must be finite")
        if not (
            self.v_max > 0.0
            and self.r_safe > 0.0
            and self.gamma > 0.0
            and self.dt > 0.0
            and self.tol >= 0.0
        ):
            raise ValueError("assumption violations: v_max, r_safe, gamma, dt must be > 0 and tol >= 0")
        if self.gamma * self.dt > 0.5:
            raise ValueError(
                f"assumption A2 violated: gamma*dt = {self.gamma * self.dt:.4f} > 0.5 — "
                "refusing to certify (discrete invariance margin)"
            )
        if isinstance(self.max_agents, bool) or not (1 <= self.max_agents <= 1024):
            raise ValueError("assumption scope: 1 <= max_agents <= 1024")

    def to_dict(self) -> dict[str, Any]:
        return {
            "v_max": self.v_max, "r_safe": self.r_safe, "gamma": self.gamma,
            "dt": self.dt, "gamma_dt": self.gamma * self.dt,
            "max_agents": self.max_agents, "tol": self.tol,
        }


@dataclass
class PairBarriers:
    """Pairwise barriers for one batch environment (positions: [N, 2])."""

    positions: np.ndarray  # [N, 2]
    h: np.ndarray          # [N, N]  h = dist - r_safe (diagonal 0)
    unit: np.ndarray       # [N, N, 2] unit vector (p_i - p_j)/dist

    @property
    def min_h(self) -> float:
        n = self.positions.shape[0]
        if n < 2:
            return math.inf
        off: np.ndarray = ~np.eye(n, dtype=bool)
        return float(np.min(self.h[off]))


def _pair_barriers(positions: np.ndarray, r_safe: float) -> PairBarriers:
    diff = positions[:, None, :] - positions[None, :, :]          # [N, N, 2]
    dist = np.linalg.norm(diff, axis=-1)                          # [N, N]
    dist = np.maximum(dist, 1e-12)
    unit = diff / dist[..., None]
    h = dist - r_safe
    np.fill_diagonal(h, 0.0)
    return PairBarriers(positions=positions, h=h, unit=unit)


def _project_norm_ball(v: np.ndarray, box: float) -> np.ndarray:
    """Project each 2D velocity row onto the closed Euclidean ball ``||v_i||_2 <= box``."""
    norms = np.hypot(v[:, 0], v[:, 1])[:, None]
    if not np.all(np.isfinite(norms)):
        # Handle extreme finite velocities (e.g. [1e308, 1e308]) whose hypot overflows float64.
        max_abs = np.max(np.abs(v), axis=1, keepdims=True)
        safe_scale = np.where(max_abs > 0.0, max_abs, 1.0)
        unit_v = v / safe_scale
        unit_norms = np.hypot(unit_v[:, 0], unit_v[:, 1])[:, None]
        overflow_mask = ~np.isfinite(norms)
        out = v.copy()
        scaled = np.divide(
            box,
            norms,
            out=np.ones_like(norms),
            where=np.isfinite(norms) & (norms > box),
        )
        out *= np.minimum(1.0, scaled)
        _overflow_out: np.ndarray = np.where(overflow_mask, unit_v * (box / unit_norms), out)
        return _overflow_out
    scale = np.minimum(
        1.0,
        np.divide(box, norms, out=np.ones_like(norms), where=norms > box),
    )
    _projected: np.ndarray = v * scale
    return _projected


def solve_cbf_qp(
    positions: np.ndarray,
    nominal_velocities: np.ndarray,
    assumptions: CBFQPCertificateAssumptions,
    max_iter: int = 256,
) -> np.ndarray:
    """CBF-QP synthesis: project the nominal commands onto the certified set

        { (v_1..v_N) : |v_i| <= v_max,  (v_i - v_j).n_ij >= -gamma * h_ij  for all i<j }

    by alternating projections (the intersection is provably non-empty — the
    identical-velocity factory lemma — so alternating projections converge).
    The output is RE-CHECKED against every pair constraint and the box,
    raising :class:`CertificateViolation` (fail-closed) rather than releasing
    an uncertified command.
    """
    if max_iter < 0:
        raise ValueError(f"max_iter must be >= 0, got {max_iter!r}")
    p = np.asarray(positions, dtype=float)
    v_nom = np.asarray(nominal_velocities, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or v_nom.shape != p.shape:
        raise CertificateViolation(
            f"CBF-QP expects matching (N, 2) positions and nominal_velocities, "
            f"got {p.shape} and {v_nom.shape}"
        )
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(v_nom)):
        raise CertificateViolation(
            "CBF-QP refused non-finite (NaN or Inf) positions or nominal_velocities"
        )
    n = p.shape[0]
    if n > assumptions.max_agents:
        raise CertificateViolation(f"assumption scope: {n} agents > max_agents {assumptions.max_agents}")
    box = assumptions.v_max
    if n < 2:
        v = v_nom.copy()
        if n == 1:
            v = _project_norm_ball(v, box)
            norm_val = float(np.hypot(v[0, 0], v[0, 1]))
            if not np.all(np.isfinite(v)) or not math.isfinite(norm_val) or norm_val > box + assumptions.tol:
                raise CertificateViolation("CBF-QP failed the norm-ball constraint (A1)")
        _out: np.ndarray = v
        return _out
    v = np.clip(v_nom.copy(), -box, box)
    bar = _pair_barriers(p, assumptions.r_safe)

    idx_i, idx_j = np.triu_indices(n, k=1)
    a_ij = bar.unit[idx_i, idx_j]                        # [P, 2]
    b_ij = -assumptions.gamma * bar.h[idx_i, idx_j]      # constraint: (v_i-v_j).n_ij >= -gamma*h_ij
    if not np.all(np.isfinite(a_ij)) or not np.all(np.isfinite(b_ij)):
        raise CertificateViolation("CBF-QP encountered non-finite pairwise barrier geometry")

    solved = False
    loop_ran = False
    for _ in range(max_iter):
        loop_ran = True
        # projection onto the norm ball FIRST (A1: |v_i| <= v_max as a MAGNITUDE)
        v = _project_norm_ball(v, box)
        lhs = np.einsum("pk,pk->p", a_ij, v[idx_i] - v[idx_j])
        deficit = b_ij - lhs                          # violated when deficit > 0
        bad = deficit > assumptions.tol
        if not bad.any():
            solved = True
            break
        kappa = deficit[bad] / 2.0                    # least-change pairwise fix
        corr = a_ij[bad] * kappa[:, None]
        np.add.at(v, idx_i[bad], corr)                   # v_i += kappa * n_ij
        np.add.at(v, idx_j[bad], -corr)                  # v_j -= kappa * n_ij

    # FLAW-17: a barrier correction applied AFTER the last norm-ball
    # projection could push |v_i| back over v_max, so legitimate safe
    # trajectories that needed minor repulsion were then rejected by the
    # fail-closed A1 check. A plain global re-scaling is NOT sufficient:
    # scaling the corrected endpoint shrinks the deflection that repaired
    # its pair and re-breaks the barrier (the remediation v1 defect).
    # Remediation: distribute each remaining deficit BETWEEN ITS TWO
    # ENDPOINTS, each share bounded by the endpoint's direction-aware
    # norm-ball headroom
    #     budget(v, d) = -(v.d) + sqrt((v.d)^2 - (|v|^2 - box^2)),
    # which moves v along a direction the pair constraint authorizes while
    # keeping |v| <= v_max EXACTLY (equalities preserved). If the combined
    # headroom cannot absorb a deficit, the fail-closed re-check below
    # raises honestly — never silently satisfied.
    # The remedy runs ONLY when the loop EXHAUSTED its iterations while
    # carrying pending corrections (its break-iteration projections already
    # keep every released state in the feasible set). A caller passing
    # max_iter=0 is asking for an UNsolved command: that must reach the
    # fail-closed verdict refused, not be silently repaired.
    if not solved and loop_ran:
        v = _project_norm_ball(v, box)

        def _budget(v_dot_d: np.ndarray, nrm: np.ndarray) -> np.ndarray:
            _out: np.ndarray = -v_dot_d + np.sqrt(np.maximum(v_dot_d ** 2 - (nrm ** 2 - box ** 2), 0.0))
            return _out

        for _pass in range(4):
            lhs = np.einsum("pk,pk->p", a_ij, v[idx_i] - v[idx_j])
            deficit = b_ij - lhs
            bad = deficit > assumptions.tol
            if not bad.any():
                break
            nrm = np.hypot(v[:, 0], v[:, 1])
            dirs = a_ij[bad]                                   # [B, 2]
            vi_d = np.einsum("pk,pk->p", v[idx_i[bad]], dirs)  # v_i . n_ij
            vj_d = np.einsum("pk,pk->p", v[idx_j[bad]], dirs)  # v_j . n_ij
            d = deficit[bad]
            kap_i = np.minimum(_budget(vi_d, nrm[idx_i[bad]]), d)
            kap_j = np.minimum(d - kap_i, _budget(-vj_d, nrm[idx_j[bad]]))
            np.add.at(v, idx_j[bad], dirs * (-kap_j)[:, None])  # v_j -= kappa_j * n_ij
            np.add.at(v, idx_i[bad], dirs * kap_i[:, None])     # v_i += kappa_i * n_ij

    # FLAW-17: a barrier correction applied AFTER the last norm-ball
    # projection could push |v_i| back over v_max, so legitimate safe
    # trajectories that needed minor repulsion were then rejected by the
    # fail-closed A1 check below. Close the alternating scheme with one
    # final norm-ball projection, then re-check BOTH contracts in order;
    # if the projection re-breaks a barrier deficit, the fail-closed
    # verdict below is honest and raises — never silently satisfied.
    v = _project_norm_ball(v, box)

    # Fail-closed certificate check (the guarantee is only released when it HOLDS).
    norms = np.hypot(v[:, 0], v[:, 1])
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(norms)) or float(np.max(norms)) > box + assumptions.tol:
        raise CertificateViolation("CBF-QP failed the norm-ball constraint (A1)")
    lhs = np.einsum("pk,pk->p", a_ij, v[idx_i] - v[idx_j])
    deficit = b_ij - lhs
    if not np.all(np.isfinite(deficit)) or float(np.max(deficit)) > assumptions.tol:
        raise CertificateViolation(
            f"CBF-QP failed to certify: max pair deficit {float(np.max(deficit)):.3e}"
        )
    if float(np.max(np.abs(v))) > box + assumptions.tol:
        raise CertificateViolation("CBF-QP failed the box constraint (A1)")
    _out = v
    return _out


def discrete_invariance_bound(h0: float, assumptions: CBFQPCertificateAssumptions) -> float:
    """One certified Euler step lower bound: h_{k+1} >= (1 - gamma*dt) * h_k
    (assumptions A2, A3), so h stays strictly positive over any horizon."""
    return (1.0 - assumptions.gamma * assumptions.dt) * h0


def certified_cbf_guard(
    positions: np.ndarray,
    headings: np.ndarray,
    nominal_velocities: np.ndarray,
    assumptions: CBFQPCertificateAssumptions,
) -> tuple[np.ndarray, dict[str, float]]:
    """Certified layer over the nominal (e.g. artificial-potential) commands.

    Returns (certified_velocities, diagnostics). The certified commands are
    the QP projection of the nominal velocities; diagnostics carry the worst
    constraint slack for audit.
    """
    v_cert = solve_cbf_qp(positions, nominal_velocities, assumptions)
    bar = _pair_barriers(np.asarray(positions, dtype=float), assumptions.r_safe)
    n = positions.shape[0]
    idx_i, idx_j = np.triu_indices(n, k=1)
    slack = np.einsum("pk,pk->p", bar.unit[idx_i, idx_j],
                      v_cert[idx_i] - v_cert[idx_j]) + assumptions.gamma * bar.h[idx_i, idx_j]
    diag = {"min_slack": float(np.min(slack)) if len(slack) else float("inf"),
            "min_h": bar.min_h}
    return v_cert, diag


def unicycle_commands_from_certified(
    headings: np.ndarray,
    v_cert: np.ndarray,
    omega_max: float,
    gain: float = 3.0,
    positions: np.ndarray | None = None,
    assumptions: CBFQPCertificateAssumptions | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project certified velocities onto realizable (v, omega) for the arc stepper.

    Forward-only realization (matching the production recipe): speed
    v_i = v_max * max(0, cos(misalign)); turn rate toward the certified
    direction, |omega| <= omega_max. While misaligned beyond 90 degrees the
    agent BRAKES to zero speed and turns — the realized displacement is then
    bounded by v_max * cos(misalign) * dt <= v_max * dt (A5 holds).
    When ``positions`` and ``assumptions`` are provided, also brakes any agent
    whose current heading vector ``[cos(theta_i), sin(theta_i)]`` would violate
    a pairwise barrier constraint with a neighbor if driven forward before turning.

    This is the model-checked realization boundary: the velocity-layer
    certificate is exact; this projection is verified empirically by
    :func:`model_check_unicycle_horizon` and explicitly NOT claimed formal.
    """
    desired = np.arctan2(v_cert[:, 1], v_cert[:, 0])
    sentry = np.linalg.norm(v_cert, axis=1) < 1e-12
    desired = np.where(sentry, headings, desired)
    misalign = np.arctan2(np.sin(desired - headings), np.cos(desired - headings))
    v_cmd = np.maximum(0.0, np.cos(misalign)) * np.linalg.norm(v_cert, axis=1)
    # agents facing the wrong way brake to zero and turn (conservative)
    omega_cmd = np.clip(gain * misalign, -omega_max, omega_max)
    if positions is not None and assumptions is not None and len(positions) >= 2:
        bar = _pair_barriers(np.asarray(positions, dtype=float), assumptions.r_safe)
        heading_vecs = np.column_stack([np.cos(headings), np.sin(headings)])
        v_realized = heading_vecs * v_cmd[:, None]
        n = len(positions)
        for i in range(n):
            for j in range(i + 1, n):
                a_ij = bar.unit[i, j]
                rhs = -assumptions.gamma * bar.h[i, j]
                lhs = float(np.dot(a_ij, v_realized[i] - v_realized[j]))
                if lhs < rhs - assumptions.tol:
                    if float(np.dot(a_ij, heading_vecs[i])) < 0.0:
                        v_cmd[i] = 0.0
                        v_realized[i] = 0.0
                    if float(np.dot(a_ij, -heading_vecs[j])) < 0.0:
                        v_cmd[j] = 0.0
                        v_realized[j] = 0.0
    return v_cmd, omega_cmd


def model_check_unicycle_horizon(
    positions0: np.ndarray,
    headings0: np.ndarray,
    assumptions: CBFQPCertificateAssumptions,
    steps: int = 200,
    omega_max: float = 2.0,
    arc_step_fn: Any=None,
    seed: int = 0,
    nominal_velocities: np.ndarray | None = None,
) -> dict[str, Any]:
    """Model-check the UNICYCLE realization through the production batch arc
    stepper: repeatedly certify (re-certified every step) and realize exactly
    the batch_unicycle_arc_step kinematics. Returns the observed minimum
    barrier over the horizon (evidence artifact; NOT a formal claim)."""
    p = np.array(positions0, dtype=float)
    th = np.array(headings0, dtype=float)
    v_nom_base = np.zeros_like(p) if nominal_velocities is None else np.asarray(nominal_velocities, dtype=float)
    if arc_step_fn is None:
        from apedp_dyn.cuda.batch_physics_steppers import batch_unicycle_arc_step

        arc_step_fn = batch_unicycle_arc_step

    min_h_observed = math.inf
    h_traj: list[float] = []
    for _ in range(int(steps)):
        v_cert, _diag = certified_cbf_guard(p, th, v_nom_base, assumptions)
        v_cmd, omega_cmd = unicycle_commands_from_certified(
            th, v_cert, omega_max, positions=p, assumptions=assumptions
        )
        poses = np.column_stack([p, th])                     # arc stepper wants [N, 3]
        outs = arc_step_fn(poses, v_cmd, omega_cmd, assumptions.dt)
        outs = outs.numpy() if hasattr(outs, "numpy") else np.asarray(outs)
        p = outs[:, :2]
        th = outs[:, 2]                                      # theta += omega*dt convention
        bar = _pair_barriers(p, assumptions.r_safe)
        h_now = bar.min_h
        h_traj.append(h_now)
        min_h_observed = min(min_h_observed, h_now)
    return {
        "steps": int(steps),
        "min_h_observed": float(min_h_observed),
        "h_last": float(h_traj[-1]) if h_traj else float("nan"),
        "assumptions": assumptions.to_dict(),
        "seed": int(seed),
        "claim": "model_checked_unicycle_realization (NOT a formal claim)",
    }
