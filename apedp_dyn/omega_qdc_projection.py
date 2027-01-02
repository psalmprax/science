"""Audit-only verification of affine dependencies at actual trace checkpoints.
Arbitrary boundary bits, exact ANF with bounded conservative opaque terms.
Guarded classical actions are abstracted by shared/fresh symbolic coordinates.
Only zero-start premises supplied by the prior full trace scan are assumed.
"""

from collections.abc import Mapping, Sequence
from typing import TypedDict

from .omega_qdc_certificate import digest
from .omega_qdc_measurement import ONE, ZERO, Algebra, Event, Polynomial, _validate_events


class ProvedCheckpoint(TypedDict):
    event: int
    relations: Mapping[int, Sequence[int]]


def verify_dependencies(
    events: Sequence[Event],
    clean: Mapping[int, Sequence[int]],
    proposals: Mapping[int, Mapping[int, Sequence[int]]],
    initial_depth: int = 0,
) -> dict[str, object]:
    _validate_events(events)
    A = Algebra(64)
    v: dict[int, Polynomial] = {}
    depth = initial_depth
    proved: list[ProvedCheckpoint] = []

    def val(q: int) -> Polynomial:
        if q not in v:
            v[q] = A.atom()
        return v[q]

    for i, (o, qs, b, _c) in enumerate(events):
        for q in clean.get(i, ()):
            v[q] = ZERO
        if i in proposals:
            if depth:
                raise ValueError("guarded checkpoint")
            rows = proposals[i]
            for q, cs in rows.items():
                if q < 840 or q in cs or len(set(cs)) != len(cs):
                    raise ValueError("projection shape")
                z: set[int] = set()
                for x in cs:
                    z ^= val(x)
                if z != val(q):
                    raise ValueError("unproved affine dependency")
            proved.append({"event": i, "relations": rows})
        base = o & 127
        if o == 129:
            depth += 1
            continue
        if o == 1:
            depth -= 1
            continue
        guarded = bool(depth or o & 128)
        if base == 80:
            v[qs[0]] = A.atom() if guarded else ZERO
        elif base in (17, 33, 49):
            q = qs[-1]
            delta = (
                A.atom()
                if guarded
                else ONE
                if base == 17
                else val(qs[0])
                if base == 33
                else A.mul(val(qs[0]), val(qs[1]))
            )
            v[q] = A.xor(val(q), delta)
        elif base in (34, 50):
            a, b = qs[-2:]
            if guarded or base == 50:
                d = A.atom()
                v[a] = A.xor(val(a), d)
                v[b] = A.xor(val(b), d)
            else:
                v[a], v[b] = val(b), val(a)
    return {
        "status": "CHECKPOINT_AFFINE_DEPENDENCE_PROOF",
        "checkpoints": proved,
        "source_sha256": digest(events),
        "opaque": len(A.opaque),
    }
