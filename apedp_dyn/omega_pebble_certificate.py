"""Independent exact proof for measured Boolean phase DAG schedules.
Truth tables represent all computational basis states; fresh HMR outcomes
are symbolic phase coefficients, so no exponential enumeration over outcomes
is needed. No import from the scheduling compiler.
"""

from collections import deque
from collections.abc import Sequence
from typing import TypedDict

from .omega_virtual_certificate import RawGate


class PebbleCandidate(TypedDict):
    operations: Sequence[RawGate]
    random_base: int
    costed: int
    width: int
    measurements: int


def verify(
    n: int,
    nodes: Sequence[tuple[str, int, int]],
    outputs: Sequence[int],
    budget: int,
    candidate: PebbleCandidate,
) -> dict[str, int | str]:
    if not 2 <= n <= 12 or len(nodes) > 16:
        raise ValueError("certificate bound")
    N = 1 << n
    (1 << N) - 1
    ref = [sum(((x >> q) & 1) << x for x in range(N)) for q in range(n)]
    for i, (op, a, right) in enumerate(nodes, n):
        if op not in ("AND", "XOR") or not 0 <= a < i or not 0 <= right < i or a == right:
            raise ValueError("node")
        ref.append(ref[a] & ref[right] if op == "AND" else ref[a] ^ ref[right])
    expected = 0
    for q in outputs:
        expected ^= ref[q]
    s = ref[:n] + [0] * budget
    phase = 0
    random_terms = {}
    seen = set()
    count = 0
    peak = n
    for o, qq, b, h in candidate["operations"]:
        if len(set(qq)) != len(qq) or any(
            type(v) is not int or not 0 <= v < n + budget for v in qq
        ):
            raise ValueError("operand")
        peak = max(peak, max(qq, default=n - 1) + 1)
        if o == "CX" and len(qq) == 2 and b is None and h is None:
            s[qq[1]] ^= s[qq[0]]
        elif o == "CCX" and len(qq) == 3 and b is None and h is None:
            s[qq[2]] ^= s[qq[0]] & s[qq[1]]
            count += 1
        elif (
            o == "HMR"
            and len(qq) == 1
            and h is None
            and type(b) is int
            and b >= candidate["random_base"]
            and b not in seen
        ):
            seen.add(b)
            random_terms[b] = s[qq[0]]
            s[qq[0]] = 0
        elif o == "CZ" and len(qq) == 2 and b is None and h is not None and h in seen:
            random_terms[h] ^= s[qq[0]] & s[qq[1]]
        elif o == "Z" and len(qq) == 1 and b is None and h is None:
            phase ^= s[qq[0]]
        else:
            raise ValueError("operation/measurement")
    if s != ref[:n] + [0] * budget or phase != expected or any(random_terms.values()):
        raise ValueError("value, signed phase or outcome-dependent phase mismatch")
    if (
        count != candidate["costed"]
        or peak > candidate["width"]
        or len(seen) != candidate["measurements"]
    ):
        raise ValueError("reported cost/width")
    return {
        "status": "EXACT_ALL_BASIS_AND_ALL_HMR_OUTCOMES",
        "basis_states": N,
        "independent_outcomes": len(seen),
        "costed": count,
        "width": peak,
    }


def optimal_cost(
    n: int,
    nodes: Sequence[tuple[str, int, int]],
    outputs: Sequence[int],
    budget: int,
    measurement: bool = True,
) -> tuple[int, int]:
    """Independent 0-1 BFS (set-valued states) on fixed-DAG pebble model.
    This certifies the optimum of this model, NOT the function globally."""
    wanted = frozenset(v for v in outputs if v >= n)
    start: tuple[frozenset[int], frozenset[int]] = (frozenset(), frozenset())
    queue = deque([(start, 0)])
    d = {start: 0}
    while queue:
        (p, seen), c = queue.popleft()
        if d[p, seen] != c:
            continue
        if not p and seen == wanted:
            return c, len(d)
        avail = set(range(n)) | p
        for i, (op, a, b) in enumerate(nodes, n):
            if a not in avail or b not in avail:
                continue
            adding = i not in p
            if adding and len(p) == budget:
                continue
            q = p ^ {i}
            ns = (frozenset(q), seen | (q & wanted))
            weight = int(op == "AND" and (adding or not measurement))
            v = c + weight
            if v < d.get(ns, 10**9):
                d[ns] = v
                if weight:
                    queue.append((ns, v))
                else:
                    queue.appendleft((ns, v))
    raise ValueError("unreachable")
