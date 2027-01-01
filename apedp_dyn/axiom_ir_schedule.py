"""Experimental checker for complete finite, clean, fixed-interface job schedules.

The reference jobs, registered wires and cap come from the caller, independently
of the solver output. No optimizer or proposer imports. Times are integer layers.
"""

import itertools
from typing import TypedDict

from .axiom_ir_certificate import _digest, _execute, _integer


class Choice(TypedDict):
    gates: list[list[str | int]]
    scratch: int
    starts: list[int]


class Job(TypedDict):
    wires: list[int]
    reference: list[list[str | int]]
    choices: list[Choice]


class Placement(TypedDict):
    choice: int
    start: int
    slots: list[int]


class ScheduleResult(TypedDict):
    placements: list[Placement]
    stream: list[list[str | int]]
    metrics: dict[str, int]


def validate_jobs(jobs: list[Job], width: int, cap: int) -> None:
    if not (
        _integer(width, 1, 100000) and _integer(cap, 0, 100000) and isinstance(jobs, list) and jobs
    ):
        raise ValueError("schedule dimensions")
    for job in jobs:
        wires = job["wires"]
        if (
            not isinstance(wires, list)
            or not 1 <= len(wires) <= 128
            or any(not _integer(w, 0, width - 1) for w in wires)
            or len(set(wires)) != len(wires)
            or not job["choices"]
        ):
            raise ValueError("invalid registered interface")
        w = len(wires)
        reference = job["reference"]
        allowed = {"X", "CX", "CCX", "SWAP", "Z", "CZ", "CCZ"}
        if not reference or any(g[0] not in allowed for g in reference):
            raise ValueError("reference gates")
        expected = _execute(w, reference)[:2]
        for choice in job["choices"]:
            gates, scratch, starts = choice["gates"], choice["scratch"], choice["starts"]
            if (
                not _integer(scratch, 0, 128)
                or not starts
                or any(not _integer(t, 0, 10**8) for t in starts)
                or len(starts) != len(set(starts))
                or not gates
                or any(g[0] not in allowed for g in gates)
            ):
                raise ValueError("invalid choice")
            # All scratch is local to this job and must be restored by its end.
            # Reserving it from first through last use is therefore sufficient.
            q = range(w, w + scratch)
            events: list[list[str | int]] = [["ALLOC_CLEAN", i] for i in q]
            events.extend(gates)
            events.extend(["RELEASE", i] for i in q)
            if _execute(w, events, scratch)[:2] != expected:
                raise ValueError("candidate value or signed phase mismatch")
            if not set(q) <= {i for g in gates for i in g[1:]}:
                raise ValueError("unused declared scratch")


def verify_schedule(
    jobs: list[Job], width: int, cap: int, result: ScheduleResult
) -> dict[str, object]:
    validate_jobs(jobs, width, cap)
    rows = result["placements"]
    if len(rows) != len(jobs):
        raise ValueError("missing or duplicate job")
    available: dict[int, int] = {}
    reserved: dict[int, list[tuple[int, int]]] = {}
    timed: list[tuple[int, int, list[str | int]]] = []
    peak = 0
    for i, (job, row) in enumerate(zip(jobs, rows, strict=False)):
        j, start, slots = row["choice"], row["start"], row["slots"]
        if not _integer(j, 0, len(job["choices"]) - 1):
            raise ValueError("invalid choice")
        choice = job["choices"][j]
        if (
            not _integer(start, 0, 10**8)
            or start not in choice["starts"]
            or len(slots) != choice["scratch"]
            or any(not _integer(s, 0, cap - 1) for s in slots)
        ):
            raise ValueError("invalid placement")
        support = job["wires"]
        for q in support:
            if available.get(q, 0) > start:
                raise ValueError("registered dependency reversed or overlapping")
            available[q] = start + len(choice["gates"])
        mapping = support + [width + s for s in slots]
        touched: dict[int, list[int]] = {}
        for step, gate in enumerate(choice["gates"], start):
            op = gate[0]
            qs: list[int] = []
            for arg in gate[1:]:
                # The signed executor has already validated each wire.
                if not _integer(arg, 0, len(mapping) - 1):
                    raise ValueError("invalid emitted wire")
                qs.append(arg)
            for q in qs:
                if q >= len(support):
                    touched.setdefault(q, []).append(step)
            timed.append((step, i, [op, *(mapping[q] for q in qs)]))
        for q, times in touched.items():
            slot = mapping[q]
            peak = max(peak, slot - width + 1)
            reserved.setdefault(slot, []).append((times[0], times[-1]))
    for uses in reserved.values():
        uses.sort()
        if any(b >= c for (_, b), (c, _) in itertools.pairwise(uses)):
            raise ValueError("physical scratch collision")
    stream = [g for _, _, g in sorted(timed)]
    cost = sum(g[0] in ("CCX", "CCZ") for g in stream)
    metrics = {
        "width": width + peak,
        "scratch": peak,
        "gates": len(stream),
        "toffoli": cost,
        "duration": max(available.values()),
    }
    if _digest(stream) != _digest(result["stream"]) or _digest(metrics) != _digest(
        result["metrics"]
    ):
        raise ValueError("incorrect emitted circuit or metrics")
    return {
        "status": "EXACT_CLEAN_SCHEDULE",
        "jobs_sha256": _digest(jobs),
        "stream_sha256": _digest(stream),
        "metrics": metrics,
    }
