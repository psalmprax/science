"""Audit-only exact nonlinear trace checkpoint dependence verification."""

from collections.abc import Mapping, Sequence

from .omega_qdc_certificate import digest
from .omega_qdc_measurement import ONE, ZERO, Algebra, Event, Polynomial, _validate_events


def verify(
    events: Sequence[Event],
    clean: Mapping[int, Sequence[int]],
    proposals: Mapping[int, Mapping[int, Sequence[Sequence[int]]]],
    initial_depth: int = 0,
) -> dict[str, object]:
    _validate_events(events)
    if type(initial_depth) is not int or not 0 <= initial_depth <= 64:
        raise ValueError("guard depth")
    A = Algebra(64)
    v: dict[int, Polynomial] = {}
    depth = initial_depth
    done = []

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
            rs = proposals[i]
            for q, ts in rs.items():
                if (
                    type(q) is not int
                    or q < 840
                    or not 1 <= len(ts) <= 16
                    or any(
                        not 1 <= len(t) <= 2
                        or len(set(t)) != len(t)
                        or any(type(x) is not int or x < 0 or x == q or x in rs for x in t)
                        for t in ts
                    )
                ):
                    raise ValueError("projection shape")
                z = ZERO
                for t in ts:
                    y = ONE
                    for x in t:
                        y = A.mul(y, val(x))
                    z = A.xor(z, y)
                if z != val(q):
                    raise ValueError("unproved nonlinear dependency")
            done.append(i)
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
    if set(done) != set(proposals):
        raise ValueError("missing checkpoint")
    return {
        "method": "EXACT_QUADRATIC_CHECKPOINT_RELATION",
        "checkpoints": done,
        "relations": sum(map(len, proposals.values())),
        "source_sha256": digest(events),
        "proposals_sha256": digest(proposals),
    }
