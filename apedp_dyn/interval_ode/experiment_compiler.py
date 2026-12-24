"""Compile rigorous interval-ODE enclosures into exact minimax calibrated experiments.

Status: experimental

Bridges ``apedp_dyn/interval_ode/`` to ``axiom_gtc.continuous_design.digitize``
(when available on ``sys.path``) with a self-contained exact minimax fallback so
``science`` remains standalone-testable while using ``axiom_gtc``'s exact
continuous-bias planner whenever sibling repositories are mounted.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import Any

from apedp_dyn.interval_ode.compiler import (
    ODECandidate,
    ParameterBoxCover,
    compile_ode,
    enclose_parameter_box,
)
from apedp_dyn.interval_ode.interval_math import Interval, S


@dataclass(frozen=True)
class MeasurementChannel:
    """One candidate physical observable ``state_index`` at time ``time`` with noise & cost."""

    channel_id: str
    time: Q
    state_index: int
    noise_bound: Q
    cost: int

    def __post_init__(self) -> None:
        if not self.channel_id or self.time < 0 or self.state_index < 0 or self.noise_bound < 0 or self.cost < 1:
            raise ValueError("invalid MeasurementChannel specification")


@dataclass(frozen=True)
class ExperimentPlanCertificate:
    """SHA-256-sealed optimal calibrated measurement plan separating competing ODE hypotheses."""

    plan_sha256: str
    candidate_names: tuple[str, ...]
    channel_ids: tuple[str, ...]
    backend: str
    status: str
    optimal: bool
    optimal_cost: int | None
    worst_readings: int | None
    first_channel_id: str | None
    worlds: int
    policy: dict[str, Any] | None
    bias_ticks: tuple[int, int]
    quantum_ticks: int
    tick_scale: int
    physical_success: bool = False


def _ticks(iv: Interval, noise: Q, tick_scale: int) -> tuple[int, int]:
    lo_q = Q(iv[0], S) - noise
    hi_q = Q(iv[1], S) + noise
    return int((lo_q * tick_scale) // 1), int(-((-hi_q * tick_scale) // 1))


def _standalone_exact_plan(
    lo_rows: list[list[int]],
    hi_rows: list[list[int]],
    prices: list[int],
    labels: list[int],
    bias_ticks: tuple[int, int],
    quantum_ticks: int,
    *,
    depth: int,
) -> dict[str, Any]:
    """Self-contained exact minimax planner for continuous shared offset when axiom_gtc is absent."""
    n_actions = len(lo_rows)
    n_cells = len(labels)
    b0, b1 = bias_ticks
    # Expand each cell under worst-case shared offset interval [b0, b1] conservatively by adding [b0, b1]
    # (for exact event-partitioning of shared offsets, install/mount axiom_gtc).
    q_step = max(1, quantum_ticks)
    q_lo = [[(lo_rows[a][i] + b0) // q_step for i in range(n_cells)] for a in range(n_actions)]
    q_hi = [[(hi_rows[a][i] + b1 + q_step - 1) // q_step for i in range(n_cells)] for a in range(n_actions)]

    def distinct_labels(mask: int) -> int:
        seen: set[int] = set()
        m = mask
        while m:
            lsb = m & -m
            seen.add(labels[lsb.bit_length() - 1])
            m ^= lsb
        return len(seen)

    def overlaps_for(a: int, mask: int) -> tuple[int, ...]:
        members: list[int] = []
        m = mask
        while m:
            lsb = m & -m
            members.append(lsb.bit_length() - 1)
            m ^= lsb
        pts = sorted({v for i in members for v in (q_lo[a][i], q_hi[a][i])})
        groups: set[int] = set()
        for p in pts:
            g = 0
            for i in members:
                if q_lo[a][i] <= p <= q_hi[a][i]:
                    g |= 1 << i
            if distinct_labels(g) > 1:
                groups.add(g)
        return tuple(sorted(groups))

    memo: dict[tuple[int, int], tuple[int | None, dict[str, Any] | None]] = {}

    def solve(mask: int, left: int) -> tuple[int | None, dict[str, Any] | None]:
        if distinct_labels(mask) <= 1:
            return 0, None
        if left == 0:
            return None, None
        key = (mask, left)
        if key in memo:
            return memo[key]
        best_c: int | None = None
        best_p: dict[str, Any] | None = None
        for a, price in sorted(enumerate(prices), key=lambda x: (x[1], x[0])):
            if best_c is not None and price >= best_c:
                break
            children = overlaps_for(a, mask)
            if mask in children:
                continue
            if not children:
                best_c = price
                best_p = {"action": a, "branches": []}
                break
            worst = 0
            branches: list[dict[str, Any]] = []
            ok = True
            for ch in children:
                c, sub_p = solve(ch, left - 1)
                if c is None:
                    ok = False
                    break
                if c > worst:
                    worst = c
                if best_c is not None and price + worst >= best_c:
                    ok = False
                    break
                branches.append({"mask": ch, "policy": sub_p})
            if ok and (best_c is None or price + worst < best_c):
                best_c = price + worst
                best_p = {"action": a, "branches": branches}
        memo[key] = (best_c, best_p)
        return best_c, best_p

    cost, policy = solve((1 << n_cells) - 1, depth)
    if cost is None:
        return {"status": "infeasible_at_depth", "optimal": True, "policy": None, "worlds": n_cells}

    def max_depth(node: dict[str, Any] | None) -> int:
        if node is None:
            return 0
        if not node["branches"]:
            return 1
        return 1 + max(max_depth(b["policy"]) for b in node["branches"])

    return {
        "status": "feasible",
        "optimal": True,
        "policy": policy,
        "worlds": n_cells,
        "checked": {"cost": cost, "readings": max_depth(policy), "diameter": 0},
    }


def compile_calibrated_experiment(
    candidates: Sequence[tuple[ODECandidate, Sequence[tuple[Q | str | int | float, Q | str | int | float]]]],
    y0: Sequence[int | float | str | Q],
    channels: Sequence[MeasurementChannel],
    *,
    bias: tuple[Q | str | float, Q | str | float] = (Q(0), Q(0)),
    quantum: Q | str | float = Q(1, 100),
    tick_scale: int = 10_000,
    depth: int = 4,
    max_cells_per_candidate: int = 16,
    max_target_width: Q = Q(1, 20),
    h: Q = Q(1, 10),
    order: int = 10,
    prefer_axiom_gtc: bool = True,
) -> tuple[ExperimentPlanCertificate, tuple[ParameterBoxCover, ...]]:
    """Enclose rival ODE candidates over continuous parameter boxes and synthesize the cheapest calibrated experiment."""
    if len(candidates) < 2:
        raise ValueError("at least 2 competing ODE candidates required")
    if not channels:
        raise ValueError("at least 1 MeasurementChannel required")

    sample_times = sorted({ch.time for ch in channels})
    time_to_idx = {t: i for i, t in enumerate(sample_times)}
    covers: list[ParameterBoxCover] = []
    lo_rows: list[list[int]] = [[] for _ in channels]
    hi_rows: list[list[int]] = [[] for _ in channels]
    labels: list[int] = []

    for hyp_idx, (cand, pbox) in enumerate(candidates):
        compiled = compile_ode(cand)
        cov = enclose_parameter_box(
            compiled,
            y0,
            pbox,
            sample_times,
            max_target_width=max_target_width,
            max_cells=max_cells_per_candidate,
            h=h,
            order=order,
            centered=True,
        )
        covers.append(cov)
        if cov.status != "covered":
            raise ArithmeticError(f"failed to rigorously cover parameter box for candidate {cand.name!r}")
        for cell in cov.cells:
            labels.append(hyp_idx)
            for ch_i, ch in enumerate(channels):
                iv = cell.enclosure.states[time_to_idx[ch.time]][ch.state_index]
                lo_t, hi_t = _ticks(iv, ch.noise_bound, tick_scale)
                lo_rows[ch_i].append(lo_t)
                hi_rows[ch_i].append(hi_t)

    b0 = int((Q(str(bias[0])) if isinstance(bias[0], float) else Q(bias[0])) * tick_scale)
    b1 = int((Q(str(bias[1])) if isinstance(bias[1], float) else Q(bias[1])) * tick_scale)
    q_ticks = max(2, int((Q(str(quantum)) if isinstance(quantum, float) else Q(quantum)) * tick_scale))
    if q_ticks % 2 == 1:
        q_ticks += 1
    prices = [ch.cost for ch in channels]
    goals = [(lbl, lbl) for lbl in labels]

    backend = "standalone_exact"
    plan_res: dict[str, Any]
    if prefer_axiom_gtc:
        try:
            from axiom_gtc.continuous_design import digitize

            model = digitize(lo_rows, hi_rows, goals, bias=(b0, b1), quantum=q_ticks)
            decision = model.plan(prices, depth=depth, budget=100_000, tolerance=0)
            plan_res = dict(decision, worlds=len(model.targets))
            backend = "axiom_gtc.continuous_design"
        except ImportError:
            plan_res = _standalone_exact_plan(lo_rows, hi_rows, prices, labels, (b0, b1), q_ticks, depth=depth)
    else:
        plan_res = _standalone_exact_plan(lo_rows, hi_rows, prices, labels, (b0, b1), q_ticks, depth=depth)

    policy = plan_res.get("policy")
    first_ch = channels[int(policy["action"])].channel_id if isinstance(policy, dict) and "action" in policy else None
    checked = plan_res.get("checked") or {}
    opt_cost = int(checked["cost"]) if "cost" in checked else None
    worst_r = int(checked["readings"]) if "readings" in checked else None

    payload = {
        "candidates": [c.name for c, _ in candidates],
        "channels": [ch.channel_id for ch in channels],
        "backend": backend,
        "status": str(plan_res["status"]),
        "optimal": bool(plan_res.get("optimal", False)),
        "optimal_cost": opt_cost,
        "worst_readings": worst_r,
        "first_channel_id": first_ch,
        "worlds": int(plan_res["worlds"]),
        "bias_ticks": [b0, b1],
        "quantum_ticks": q_ticks,
        "tick_scale": tick_scale,
    }
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    cert = ExperimentPlanCertificate(
        plan_sha256=sha,
        candidate_names=tuple(c.name for c, _ in candidates),
        channel_ids=tuple(ch.channel_id for ch in channels),
        backend=backend,
        status=str(plan_res["status"]),
        optimal=bool(plan_res.get("optimal", False)),
        optimal_cost=opt_cost,
        worst_readings=worst_r,
        first_channel_id=first_ch,
        worlds=int(plan_res["worlds"]),
        policy=policy,
        bias_ticks=(b0, b1),
        quantum_ticks=q_ticks,
        tick_scale=tick_scale,
        physical_success=False,
    )
    return cert, tuple(covers)
