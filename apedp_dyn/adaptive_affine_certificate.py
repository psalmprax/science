"""Independent checker of in-place affine pivot-exchange compilation.

All linear steps are checked by explicit source/physical coordinate equations;
nonlinear and phase steps by the independent parity-class proof. The checker
never imports a synthesis implementation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TypedDict

from .fixed_affine_certificate import Gate, _bits, _check_adapter, _event, _reduce, _span


class AdaptiveResult(TypedDict):
    width: int
    initial_constraints: Mapping[int | str, int | str]
    final_constraints: Mapping[int | str, int | str]
    input_physical_to_original: Sequence[int]
    output_physical_to_original: Sequence[int]
    encode: Sequence[Gate]
    decode: Sequence[Gate]
    operations: list[Gate]
    trace: Sequence[tuple[int, int | None]]


def verify_adaptive_affine(n: int, initial_rows: Iterable[int], source: Iterable[Gate], result: AdaptiveResult) -> dict[str, bool | int]:
    if not __debug__:
        raise RuntimeError("Proof checking requires assertions enabled")
    w = result["width"]
    C = 1 << w
    ini = {
        int(q): int(v, 16) if isinstance(v, str) else v
        for q, v in result["initial_constraints"].items()
    }
    fin = {
        int(q): int(v, 16) if isinstance(v, str) else v
        for q, v in result["final_constraints"].items()
    }
    assert len(ini) == n - w and 0 < w <= n
    root = _span(initial_rows)
    assert len(root) == len(ini) and all(_reduce(r, root) == 0 for r in ini.values())
    free = result["input_physical_to_original"]
    out = result["output_physical_to_original"]
    assert len(set(free)) == len(free) == w and len(set(out)) == len(out) == w
    _check_adapter(n, ini, free, result["encode"])
    _check_adapter(n, fin, out, result["decode"])
    loc = {q: i for i, q in enumerate(free)}
    omitted = {
        q: sum(1 << loc[j] for j in _bits((r & ((1 << n) - 1)) ^ (1 << q))) | (((r >> n) & 1) << w)
        for q, r in ini.items()
    }

    def expr(q: int) -> int:
        return 1 << loc[q] if q in loc else omitted[q]

    newest = result["operations"]
    trace = result["trace"]
    source = list(source)
    assert len(trace) == len(source)
    cursor = depth = classes = events = exchanges = 0
    for gate, (end, newlogical) in zip(source, trace, strict=False):
        op, q, b, g = gate
        assert cursor <= end <= len(newest)
        chunk = newest[cursor:end]
        cursor = end
        assert all(0 <= x < n for x in q)
        if op in ("CX", "X", "SWAP"):
            assert not depth and g is None and b is None
            if op == "SWAP":
                assert not chunk and newlogical is None
                a, t = q
                values = {a: expr(t), t: expr(a)}
                aa, tt = loc.pop(a, None), loc.pop(t, None)
                if aa is not None:
                    loc[t] = aa
                if tt is not None:
                    loc[a] = tt
                for j in (a, t):
                    omitted.pop(j, None)
                    if j not in loc:
                        omitted[j] = values[j]
                continue
            t = q[-1]
            desired = expr(t) ^ (expr(q[0]) if op == "CX" else C)
            if t not in loc:
                assert newlogical is None and not chunk
                omitted[t] = desired
                continue
            s = loc[t]
            newq = t if newlogical is None else newlogical
            if newlogical is not None:
                assert op == "CX" and newq in omitted and not desired >> s & 1
                desired_slot = omitted[newq]
                exchanges += 1
            else:
                desired_slot = desired
            physical = 1 << s
            for o, qq, bb, gg in chunk:
                assert bb is None and gg is None and qq[-1] == s
                if o == "X":
                    assert len(qq) == 1
                    physical ^= C
                elif o == "CX":
                    assert len(qq) == 2 and qq[0] != s and 0 <= qq[0] < w
                    physical ^= 1 << qq[0]
                else:
                    raise AssertionError(o)
            assert physical == desired_slot and physical >> s & 1
            if newlogical is not None:
                del omitted[newq]
                del loc[t]
                loc[newq] = s
                omitted[t] = desired
            inverse = physical ^ (1 << s)
            # Exact pullback into the new physical coordinate basis.
            omitted = {j: r ^ (inverse if r >> s & 1 else 0) for j, r in omitted.items()}
            continue
        assert newlogical is None
        if op in ("CCX", "NEG", "Z", "CZ", "CCZ"):
            rr = [expr(j) for j in range(n)]
            direction = None
            if op == "CCX":
                assert not depth and g is None and q[2] in loc
                direction = 1 << loc[q[2]]
            classes += _event(
                w, gate, chunk, [v & (C - 1) for v in rr], [v >> w for v in rr], direction
            )
            events += 1
        else:
            assert op in (
                "BIT_STORE0",
                "BIT_STORE1",
                "BIT_INVERT",
                "PUSH_CONDITION",
                "POP_CONDITION",
            )
            assert chunk == [gate]
            if op == "PUSH_CONDITION":
                assert g is not None
                depth += 1
            if op == "POP_CONDITION":
                assert depth > 0
                depth -= 1
    assert cursor == len(newest) and depth == 0
    assert loc == {q: i for i, q in enumerate(out)}
    assert set(omitted) == set(fin) and len(omitted) == n - w
    for _q, r in fin.items():
        v = ((r >> n) & 1) << w
        for j in _bits(r & ((1 << n) - 1)):
            v ^= expr(j)
        assert not v
    orig = sum(x[0] in ("CCX", "CCZ", "CSWAP") for x in source)
    new = sum(x[0] in ("CCX", "CCZ", "CSWAP") for x in newest)
    assert new <= orig
    return {
        "verified": True,
        "width": w,
        "event_certificates": events,
        "affine_classes": classes,
        "linear_steps_verified": len(source)
        - events
        - sum(
            x[0].startswith("BIT_") or x[0] in ("PUSH_CONDITION", "POP_CONDITION") for x in source
        ),
        "pivot_exchanges": exchanges,
        "source_toffoli": orig,
        "candidate_toffoli": new,
    }
