"""Independent exact proof checker for fixed-affine quotient event traces.

For each nonlinear or diagonal event, partition the arbitrary compact input
space by the source control parity values (at most eight affine subspaces).
Under each class the emitted sequence must act affinely and the phase must
be constant. Compare to the original update on every class. No compiler
imports or probabilistic equivalence. Source initial equations are separately
established by the source-support interpreter.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TypeAlias, TypedDict

Gate: TypeAlias = tuple[str, tuple[int, ...], int | None, int | None]


class FixedCertificate(TypedDict):
    width: int
    initial_constraints: Mapping[int | str, int | str]
    final_constraints: Mapping[int | str, int | str]
    input_physical_to_original: Sequence[int]
    output_physical_to_original: Sequence[int]
    encode: Sequence[Gate]
    decode: Sequence[Gate]
    events: Sequence[tuple[int, int, str | None]]
    operations: list[Gate]
    final_offset: int


def _parity(a: int, b: int) -> int:
    return (a & b).bit_count() & 1


def _insert(b: dict[int, int], row: int) -> bool:
    while row:
        p = row.bit_length() - 1
        if p in b:
            row ^= b[p]
        else:
            b[p] = row
            return True
    return False


def _span(rows: Iterable[int]) -> dict[int, int]:
    b: dict[int, int] = {}
    for v in rows:
        _insert(b, v)
    return b


def _reduce(v: int, b: Mapping[int, int]) -> int:
    # Iterate pivot columns, independent of any constant bit position.
    for p, r in sorted(b.items(), reverse=True):
        if v >> p & 1:
            v ^= r
    return v


def _equations(rows: Iterable[int], width: int) -> dict[int, int] | None:
    """Eliminate input variables, leaving contradiction bit width if present."""
    b: dict[int, int] = {}
    m = (1 << width) - 1
    for v in rows:
        while v & m:
            p = (v & m).bit_length() - 1
            if p in b:
                v ^= b[p]
            else:
                b[p] = v
                break
        else:
            if v:
                return None
    return b


def _bits(x: int) -> Iterator[int]:
    while x:
        t = x & -x
        yield t.bit_length() - 1
        x ^= t


def _check_adapter(
    n: int, rows: Mapping[int, int], keep: Sequence[int], ops: Sequence[Gate]
) -> None:
    assert set(rows) | set(keep) == set(range(n)) and not set(rows) & set(keep)
    expected: list[Gate] = []
    for q, r in rows.items():
        assert r >> q & 1 and not (set(_bits(r & ((1 << n) - 1))) & set(rows) - {q})
        if r >> n & 1:
            expected.append(("X", (q,), None, None))
        expected.extend(("CX", (x, q), None, None) for x in _bits((r & ((1 << n) - 1)) ^ (1 << q)))
    assert list(ops) == expected


def _event(
    width: int,
    gate: Gate,
    chunk: Sequence[Gate],
    rows: Sequence[int],
    constant: Sequence[int],
    direction: int | None,
) -> int:
    op, q, _bit, cond = gate
    C = 1 << width
    controls = q[:2] if op == "CCX" else q
    forms = [rows[x] | (constant[x] << width) for x in controls]
    if op == "CCX":
        assert direction and direction < C
        assert all(_parity(v, direction) == (j == q[2]) for j, v in enumerate(rows))
    else:
        assert direction is None
    touched = {x for o, qq, b, g in chunk for x in qq}
    if direction:
        assert set(_bits(direction)) <= touched
    for o, qq, b, g in chunk:
        assert all(0 <= x < width for x in qq) and b is None
        if o in ("NEG", "Z", "CZ", "CCZ"):
            assert op != "CCX" and g == cond
        else:
            assert o in ("X", "CX", "SWAP", "CCX") and g is None
            if o == "CCX":
                assert op == "CCX"
    classes = 0
    for assignment in range(1 << len(forms)):
        eq = _equations(
            [v ^ (((assignment >> i) & 1) << width) for i, v in enumerate(forms)], width
        )
        if eq is None:
            continue
        classes += 1
        init = {x: _reduce(1 << x, eq) for x in touched}
        cur = init.copy()
        phase = 0
        for o, qq, b, _g in chunk:
            if o == "X":
                cur[qq[0]] ^= C
            elif o == "CX":
                cur[qq[1]] ^= cur[qq[0]]
            elif o == "SWAP":
                cur[qq[0]], cur[qq[1]] = cur[qq[1]], cur[qq[0]]
            elif o == "CCX":
                a, b, t = qq
                assert cur[a] in (0, C) and cur[b] in (0, C)
                cur[t] ^= cur[a] & cur[b]
            elif o in ("NEG", "Z", "CZ", "CCZ"):
                assert all(cur[x] in (0, C) for x in qq)
                phase ^= int(all(cur[x] == C for x in qq))
            else:
                raise AssertionError(o)
        prod = int(assignment == (1 << len(forms)) - 1)
        if direction is not None:
            assert phase == 0
            assert all(
                cur[x] == init[x] ^ ((prod * ((direction >> x) & 1)) << width) for x in touched
            )
        else:
            assert cur == init and phase == prod
    assert classes > 0
    # When inline guard false, only phase cores are skipped and the same
    # reversible value sequence is proved to be identity on every class.
    return classes


def verify_fixed_affine(
    n: int, initial_rows: Iterable[int], source: Sequence[Gate], result: FixedCertificate
) -> dict[str, int | bool]:
    if not __debug__:
        raise RuntimeError("Proof checking requires assertions enabled")
    width = result["width"]
    C = 1 << width
    assert 0 < width <= n
    ini = {
        int(q): int(v, 16) if isinstance(v, str) else v
        for q, v in result["initial_constraints"].items()
    }
    fin = {
        int(q): int(v, 16) if isinstance(v, str) else v
        for q, v in result["final_constraints"].items()
    }
    assert len(ini) == n - width
    root = _span(initial_rows)
    assert len(root) == len(ini) and all(_reduce(r, root) == 0 for r in ini.values())
    free = result["input_physical_to_original"]
    kept = result["output_physical_to_original"]
    assert len(set(free)) == len(free) == width and len(set(kept)) == len(kept) == width
    _check_adapter(n, ini, free, result["encode"])
    _check_adapter(n, fin, kept, result["decode"])
    mp = {q: i for i, q in enumerate(free)}
    rows = [
        1 << mp[q]
        if q in mp
        else sum(1 << mp[x] for x in _bits((ini[q] & ((1 << n) - 1)) ^ (1 << q)))
        for q in range(n)
    ]
    const = [(ini.get(q, 0) >> n) & 1 for q in range(n)]
    events = iter(result["events"])
    new = result["operations"]
    cursor = 0
    depth = 0
    classes = 0
    count = 0
    for gate in source:
        op, q, b, g = gate
        assert all(0 <= x < n for x in q)
        if op in ("CX", "SWAP", "X"):
            assert not depth and g is None and b is None
            if op == "CX":
                a, t = q
                rows[t] ^= rows[a]
                const[t] ^= const[a]
            elif op == "SWAP":
                a, t = q
                rows[a], rows[t] = rows[t], rows[a]
                const[a], const[t] = const[t], const[a]
            else:
                const[q[0]] ^= 1
            continue
        lo, hi, d = next(events)
        assert lo == cursor and lo <= hi <= len(new)
        chunk = new[lo:hi]
        cursor = hi
        if op in ("CCX", "NEG", "Z", "CZ", "CCZ"):
            assert b is None and (op != "CCX" or (not depth and g is None and d is not None))
            classes += _event(
                width, gate, chunk, rows, const, int(d, 16) if d is not None else None
            )
            count += 1
        else:
            assert op in (
                "BIT_STORE0",
                "BIT_STORE1",
                "BIT_INVERT",
                "PUSH_CONDITION",
                "POP_CONDITION",
            )
            assert d is None and chunk == [gate]
            if op == "PUSH_CONDITION":
                assert g is not None
                depth += 1
            if op == "POP_CONDITION":
                assert depth > 0
                depth -= 1
    assert not depth and next(events, None) is None and cursor == result["final_offset"]
    F = [1 << i for i in range(width)]
    for op, q, b, g in new[cursor:]:
        assert b is None and g is None
        if op == "X":
            F[q[0]] ^= C
        elif op == "CX":
            F[q[1]] ^= F[q[0]]
        elif op == "SWAP":
            F[q[0]], F[q[1]] = F[q[1]], F[q[0]]
        else:
            raise AssertionError(op)
    assert F == [rows[q] | (const[q] << width) for q in kept]
    for _q, r in fin.items():
        out = 0
        for j in _bits(r & ((1 << n) - 1)):
            out ^= rows[j] | (const[j] << width)
        out ^= ((r >> n) & 1) << width
        assert not out
    orig_t = sum(x[0] in ("CCX", "CCZ", "CSWAP") for x in source)
    new_t = sum(x[0] in ("CCX", "CCZ", "CSWAP") for x in new)
    assert new_t <= orig_t
    return {
        "verified": True,
        "width": width,
        "event_certificates": count,
        "affine_classes": classes,
        "source_toffoli": orig_t,
        "candidate_toffoli": new_t,
    }
