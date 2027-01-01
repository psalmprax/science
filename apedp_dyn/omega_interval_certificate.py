"""Independent overlap and interval-clique certificate for fixed lifetimes."""

import itertools
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import TypeAlias, TypeGuard

Lifetime: TypeAlias = tuple[int, int, int, str]


def _integer(x: object) -> TypeGuard[int]:
    return type(x) is int and x >= 0


def _lifetime(row: object) -> Lifetime:
    if not isinstance(row, (tuple, list)) or len(row) != 4:
        raise ValueError("interval shape")
    q, a, b, kind = row
    if (
        not (_integer(q) and _integer(a) and _integer(b))
        or a >= b
        or not isinstance(kind, str)
        or kind not in ("HMR", "ZERO", "END")
    ):
        raise ValueError("invalid lifetime")
    return q, a, b, kind


def verify_allocation(
    intervals: Iterable[Sequence[object]], result: Mapping[str, object]
) -> dict[str, object]:
    if (
        not isinstance(result, Mapping)
        or not {"allocation", "slots", "peak", "witness"} <= result.keys()
    ):
        raise ValueError("certificate shape")
    if result.get("schema", "axiom.interval-allocation/v1") != "axiom.interval-allocation/v1":
        raise ValueError("unsupported certificate schema")
    raw_allocation = result["allocation"]
    if not isinstance(raw_allocation, (tuple, list)):
        raise ValueError("allocation shape")
    slots, claimed_peak = result["slots"], result["peak"]
    if not _integer(slots) or not _integer(claimed_peak):
        raise ValueError("invalid slot count")
    normalized = [_lifetime(r) for r in intervals]
    allocation = []
    for row in raw_allocation:
        if not isinstance(row, (tuple, list)) or len(row) != 5:
            raise ValueError("allocation shape")
        q, a, b, kind = _lifetime(row[:4])
        s = row[4]
        if not _integer(s) or s >= slots:
            raise ValueError("slot range")
        allocation.append((q, a, b, kind, s))
    if sorted(normalized) != sorted(r[:4] for r in allocation):
        raise ValueError("interval mismatch")
    byslot: dict[int, list[tuple[int, int]]] = defaultdict(list)
    bywire: dict[int, list[tuple[int, int]]] = defaultdict(list)
    events: dict[int, int] = defaultdict(int)
    for q, a, b, _kind, s in allocation:
        byslot[s].append((a, b))
        bywire[q].append((a, b))
        events[a] += 1
        events[b] -= 1
    for ranges in (*byslot.values(), *bywire.values()):
        ranges.sort()
        if any(b > c for (_, b), (c, _) in itertools.pairwise(ranges)):
            raise ValueError("collision")
    k = peak = 0
    for x in sorted(events):
        k += events[x]
        peak = max(k, peak)
    if k or peak != slots or peak != claimed_peak:
        raise ValueError("nonoptimal/incorrect")
    w = result["witness"]
    if (peak and not _integer(w)) or (not peak and w is not None):
        raise ValueError("invalid witness")
    owners = [q for q, a, b, _ in normalized if a <= w < b] if _integer(w) else []
    if len(owners) != peak or len(set(owners)) != peak:
        raise ValueError("clique")
    return {
        "status": "EXACT_FIXED_LIFETIME_COLORING",
        "peak_slots": peak,
        "witness_gate": w,
        "witness_wires": owners,
        "interval_count": len(normalized),
    }
