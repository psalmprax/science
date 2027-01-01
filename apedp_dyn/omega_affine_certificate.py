"""Independent graph optimality and affine hypothesis verification.

The graph proof is for the generated CNOT-only linear part, not general
quantum gate libraries, global phase-polynomial costs or competition scores.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from typing import TypedDict


def prove_distances(n: int, dist: Mapping[tuple[int, ...], int]) -> dict[str, object]:
    if type(n) is not int or not 1 <= n <= 4:
        raise ValueError("width bound")
    root = tuple(2**i for i in range(n))
    expected = 1
    for k in range(n):
        expected *= 2**n - 2**k
    if len(dist) != expected or dist.get(root) != 0:
        raise ValueError("incomplete graph or incorrect root")
    checks = 0
    for rows, d in dist.items():
        if (
            len(rows) != n
            or any(type(r) is not int or not 0 < r < 2**n for r in rows)
            or type(d) is not int
            or d < 0
            or (d == 0) != (rows == root)
        ):
            raise ValueError("invalid graph entry")
        predecessors = 0
        # Independent traversal: inspect every elementary row addition.
        for target in range(n):
            for control in range(n):
                if control == target:
                    continue
                neighbor = tuple(
                    r ^ rows[control] if i == target else r for i, r in enumerate(rows)
                )
                checks += 1
                if neighbor not in dist or abs(dist[neighbor] - d) > 1:
                    raise ValueError("violated closure or distance inequality")
                predecessors += dist[neighbor] == d - 1
        if d and not predecessors:
            raise ValueError("missing descending witness")
    digest = sha256(
        json.dumps(sorted((k, v) for k, v in dist.items()), separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "status": "EXACT_CNOT_DISTANCE_GRAPH",
        "width": n,
        "states": expected,
        "edge_checks": checks,
        "diameter": max(dist.values()),
        "digest": digest,
    }


class AffineClaim(TypedDict):
    rows: Sequence[int]
    offset: int
    phase_mask: int
    phase_constant: int


def falsify_affine(
    n: int,
    claim: AffineClaim,
    observe: Callable[[int], Sequence[int]],
    *,
    probes: Sequence[int] = (),
) -> dict[str, object]:
    if type(n) is not int or not 1 <= n <= 4:
        raise ValueError("width bound")
    rows = tuple(claim["rows"])
    off = claim["offset"]
    mask = claim["phase_mask"]
    const = claim["phase_constant"]
    if (
        len(rows) != n
        or any(type(r) is not int or not 0 <= r < 1 << n for r in rows)
        or any(type(r) is not int or not 0 <= r < 1 << n for r in (off, mask))
        or type(const) is not int
        or const not in (0, 1)
    ):
        raise ValueError("invalid claim")
    order = tuple(dict.fromkeys((*probes, *range(1 << n))))
    if any(type(x) is not int or not 0 <= x < 1 << n for x in order):
        raise ValueError("invalid probe")
    for k, x in enumerate(order, 1):
        y = sum(((r & x).bit_count() % 2) << j for j, r in enumerate(rows)) ^ off
        p = ((mask & x).bit_count() % 2) ^ const
        actual = observe(x)
        if tuple(actual) != (y, p):
            return {
                "status": "COUNTEREXAMPLE",
                "input": x,
                "expected": [y, p],
                "observed": list(actual),
                "checked": k,
            }
    return {"status": "EXACT_AFFINE_MODEL", "checked": len(order)}
