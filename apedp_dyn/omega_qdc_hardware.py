"""Audit-only validation of an abstract graph/factory schedule and explicit
surface-code scaling model. Not a physical fault-tolerance certificate."""

import itertools
from collections.abc import Sequence
from fractions import Fraction
from typing import Literal, TypedDict

from .omega_qdc_certificate import digest
from .omega_qdc_scalable import validate


class HardwareProfile(TypedDict):
    edges: Sequence[Sequence[int]]
    durations: dict[str, int]
    factories: int
    factory_period: int
    factory_location_cost: int
    factory_patches: int
    physical_error_ppm: int
    threshold_ppm: int
    risk_ppb: int
    max_distance: int


class ScheduleRow(TypedDict):
    gate: int
    start: int
    end: int
    factory: int | None


IntegerProfileKey = Literal[
    "factories",
    "factory_period",
    "factory_location_cost",
    "factory_patches",
    "physical_error_ppm",
    "threshold_ppm",
    "risk_ppb",
    "max_distance",
]


def verify_schedule(
    n: int, raw_gates: object, profile: HardwareProfile, rows: Sequence[ScheduleRow]
) -> dict[str, object]:
    g = validate(n, raw_gates)
    keys = {
        "edges",
        "durations",
        "factories",
        "factory_period",
        "factory_location_cost",
        "factory_patches",
        "physical_error_ppm",
        "threshold_ppm",
        "risk_ppb",
        "max_distance",
    }
    if n > 128 or not isinstance(profile, dict) or set(profile) != keys:
        raise ValueError("hardware profile")
    bounds: list[tuple[IntegerProfileKey, int, int]] = [
        ("factories", 1, 128),
        ("factory_period", 1, 1000000),
        ("factory_location_cost", 1, 1000000),
        ("factory_patches", 1, 1000000),
        ("physical_error_ppm", 1, 999999),
        ("threshold_ppm", 2, 1000000),
        ("risk_ppb", 1, 1000000000),
        ("max_distance", 3, 99),
    ]
    for key, low, h in bounds:
        if type(profile[key]) is not int or not low <= profile[key] <= h:
            raise ValueError(key)
    if (
        not profile["physical_error_ppm"] < profile["threshold_ppm"]
        or profile["max_distance"] % 2 == 0
    ):
        raise ValueError("invalid model domain")
    es = profile["edges"]
    ds = profile["durations"]
    if (
        not isinstance(es, (list, tuple))
        or len(es) > n * (n - 1) // 2
        or any(
            not isinstance(e, (list, tuple))
            or len(e) != 2
            or any(type(q) is not int or not 0 <= q < n for q in e)
            or e[0] >= e[1]
            for e in es
        )
        or len(set(map(tuple, es))) != len(es)
    ):
        raise ValueError("graph")
    if (
        not isinstance(ds, dict)
        or any(type(v) is not int or not 1 <= v <= 1000000 for v in ds.values())
        or any(op not in ds for op, *q in g if q)
    ):
        raise ValueError("durations")
    if not isinstance(rows, (list, tuple)) or len(rows) != len(g):
        raise ValueError("schedule length")
    last = [0] * n
    f: list[list[int]] = [[] for _ in range(profile["factories"])]
    edges = set(map(tuple, es))
    cycles = 0
    t = 0
    for i, ((op, *q), r) in enumerate(zip(g, rows, strict=False)):
        if (
            not isinstance(r, dict)
            or set(r) != {"gate", "start", "end", "factory"}
            or any(type(v) is not int for v in (r["gate"], r["start"], r["end"]))
            or r["gate"] != i
            or not 0 <= r["start"] <= r["end"]
        ):
            raise ValueError("schedule row")
        a, b, j = r["start"], r["end"], r["factory"]
        cycles = max(cycles, b)
        if not q:
            if a != 0 or b != 0 or j is not None:
                raise ValueError("global phase timing")
            continue
        if (
            (len(q) == 2 and tuple(sorted(q)) not in edges)
            or b - a != ds[op]
            or any(a < last[k] for k in q)
        ):
            raise ValueError("dependency/edge/duration")
        for k in q:
            last[k] = b
        if op in ("T", "TDG"):
            if type(j) is not int or not 0 <= j < len(f):
                raise ValueError("factory index")
            f[j].append(a)
            t += 1
        elif j is not None:
            raise ValueError("unneeded factory")
    for a in f:
        a.sort()
        period = profile["factory_period"]
        if (a and a[0] < period) or any(y - x < period for x, y in itertools.pairwise(a)):
            raise ValueError("magic-state supply")
    locations = n * cycles + t * profile["factory_location_cost"]
    ratio = Fraction(profile["physical_error_ppm"], profile["threshold_ppm"])
    risk = Fraction(profile["risk_ppb"], 10**9)
    e: dict[str, object]
    for d in range(3, profile["max_distance"] + 1, 2):
        failure = locations * ratio ** ((d + 1) // 2) / 10
        if failure <= risk:
            physical_qubits = 2 * d * d * (n + profile["factories"] * profile["factory_patches"])
            e = {
                "status": "MODEL_ESTIMATE_ONLY",
                "distance": d,
                "logical_cycles": cycles,
                "logical_locations_proxy": locations,
                "t_count": t,
                "physical_qubit_proxy": physical_qubits,
                "physical_cycle_proxy": d * cycles,
                "space_time_proxy": physical_qubits * d * cycles,
                "model_failure_bound_fraction": [failure.numerator, failure.denominator],
            }
            break
    else:
        e = {
            "status": "MODEL_BUDGET_NOT_MET",
            "logical_cycles": cycles,
            "logical_locations_proxy": locations,
            "t_count": t,
        }
    return {
        "status": "VALIDATED_ABSTRACT_SCHEDULE",
        "schedule_sha256": digest(rows),
        "profile_sha256": digest(profile),
        "model": e,
    }
