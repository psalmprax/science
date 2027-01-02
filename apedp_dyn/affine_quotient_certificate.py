"""Independent checker for dynamic affine quotient certificates.

No compiler dependency. The caller must establish the initial constraints on
the actual source input domain. The certificate proves the local conditional
monomial/phase circuit on that subspace, including clean-slot restoration.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Literal, TypeAlias, TypedDict

Gate: TypeAlias = tuple[str, tuple[int, ...], int | None, int | None]
Move: TypeAlias = tuple[int, int, str]


class AffineCertificate(TypedDict):
    width: int
    initial_constraints: Mapping[int | str, int | str]
    final_constraints: Mapping[int | str, int | str]
    input_physical_to_original: Sequence[int | None]
    output_physical_to_original: Sequence[int | None]
    encode: Sequence[Gate]
    decode: Sequence[Gate]
    operations: Sequence[Gate]
    trace: Sequence[tuple[Sequence[Move], Sequence[Move]]]


def _basis(rows: Iterable[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for v in rows:
        while v:
            top = v.bit_length() - 1
            if top in out:
                v ^= out[top]
            else:
                out[top] = v
                break
    return out


def _member(v: int, b: Mapping[int, int]) -> bool:
    while v:
        top = v.bit_length() - 1
        if top not in b:
            return False
        v ^= b[top]
    return True


def _support(v: int) -> Iterator[int]:
    while v:
        i = (v & -v).bit_length() - 1
        yield i
        v ^= 1 << i


def _update(n: int, rows: list[int], gate: Gate) -> list[int]:
    op, q, _bit, cond = gate
    forgotten = []
    if op == "CCX" or (cond is not None and op in ("CX", "X", "HMR")):
        forgotten = [q[-1]]
    if op == "CSWAP" or (cond is not None and op == "SWAP"):
        forgotten = list(q[-2:])
    if op == "HMR" and cond is None:
        forgotten = list(q)
    for t in forgotten:
        v = [r for r in rows if r >> t & 1]
        w = [r for r in rows if not r >> t & 1]
        rows = w + [r ^ v[0] for r in v[1:]]
    if op == "HMR" and cond is None:
        rows += [1 << q[0]]
    if cond is None:
        if op == "X":
            rows = [r ^ (((r >> q[0]) & 1) << n) for r in rows]
        if op == "CX":
            rows = [r ^ (((r >> q[1]) & 1) << q[0]) for r in rows]
        if op == "SWAP":
            rows = [
                r ^ ((((r >> q[0]) ^ (r >> q[1])) & 1) * ((1 << q[0]) | (1 << q[1]))) for r in rows
            ]
    return rows


def _correction(n: int, q: int, slot: int, r: int, loc: Mapping[int, int]) -> list[Gate]:
    assert r >> q & 1 and r >> (n + 1) == 0
    ops: list[Gate] = [("X", (slot,), None, None)] if r >> n & 1 else []
    ops.extend(
        ("CX", (loc[x], slot), None, None) for x in _support((r & ((1 << n) - 1)) ^ (1 << q))
    )
    return ops


def verify_affine_window(
    n: int, initial_rows: Iterable[int], source: Sequence[Gate], certificate: AffineCertificate
) -> dict[str, int | bool]:
    """Raise AssertionError on a bad trace; return exact replay statistics."""
    if not __debug__:
        raise RuntimeError("Proof checking requires Python assertions enabled")
    arity = {
        "NEG": 0,
        "Z": 1,
        "X": 1,
        "CZ": 2,
        "CX": 2,
        "SWAP": 2,
        "CCZ": 3,
        "CCX": 3,
        "CSWAP": 3,
        "HMR": 1,
        "BIT_STORE0": 0,
        "BIT_STORE1": 0,
        "BIT_INVERT": 0,
    }
    assert n > 0
    source = list(source)
    for op, q, bit, cond in source:
        assert op in arity and len(q) == arity[op] and len(set(q)) == len(q)
        assert all(0 <= x < n for x in q)
        assert (op == "HMR" or op.startswith("BIT_")) == (bit is not None)
        assert bit is None or bit >= 0
        assert cond is None or cond >= 0
    width = certificate["width"]
    assert 0 <= width <= n + 3
    ini = {
        int(q): int(r, 16) if isinstance(r, str) else r
        for q, r in certificate["initial_constraints"].items()
    }
    fin = {
        int(q): int(r, 16) if isinstance(r, str) else r
        for q, r in certificate["final_constraints"].items()
    }
    base = list(ini.values())
    root = _basis(initial_rows)
    assert len(root) == len(base) and all(_member(r, root) for r in base)
    new = list(certificate["operations"])
    trace = certificate["trace"]
    assert len(trace) == len(source)
    full = {q: q for q in range(n)}

    def layout(
        which: Literal["input_physical_to_original", "output_physical_to_original"],
    ) -> dict[int, int]:
        seq = certificate[which]
        assert len(seq) == width
        loc = {q: i for i, q in enumerate(seq) if q is not None}
        assert len(loc) == sum(q is not None for q in seq) and all(0 <= q < n for q in loc)
        return loc

    def adapter(
        name: Literal["encode", "decode"], rows: Mapping[int, int], loc: Mapping[int, int]
    ) -> None:
        assert set(rows) | set(loc) == set(range(n)) and not set(rows) & set(loc)
        for q, r in rows.items():
            assert not (set(_support(r & ((1 << n) - 1))) & set(rows) - {q})
        assert list(certificate[name]) == [
            g for q, r in rows.items() for g in _correction(n, q, q, r, full)
        ]

    loc = layout("input_physical_to_original")
    adapter("encode", ini, loc)
    cursor = 0
    peak = len(loc)
    count = 0
    for gate, (copies, releases) in zip(source, trace, strict=False):
        e = _basis(base)
        for wire, s, h in copies:
            r = int(h, 16)
            assert (
                0 <= s < width
                and 0 <= wire < n
                and s not in loc.values()
                and wire not in loc
                and _member(r, e)
            )
            gs = _correction(n, wire, s, r, loc)
            assert new[cursor : cursor + len(gs)] == gs
            cursor += len(gs)
            loc[wire] = s
            count += 1
        peak = max(peak, len(loc))
        op, q, b, g = gate
        assert new[cursor] == (op, tuple(loc[x] for x in q), b, g)
        cursor += 1
        base = _update(n, base, gate)
        e = _basis(base)
        for wire, s, h in releases:
            r = int(h, 16)
            assert loc[wire] == s and _member(r, e)
            gs = _correction(n, wire, s, r, loc)
            assert new[cursor : cursor + len(gs)] == gs
            cursor += len(gs)
            del loc[wire]
            count += 1
        assert len(set(loc.values())) == len(loc)
    assert cursor == len(new) and peak <= width and loc == layout("output_physical_to_original")
    e = _basis(base)
    assert len(fin) == len(e) and all(_member(r, e) for r in fin.values())
    adapter("decode", fin, loc)
    return {
        "verified": True,
        "width": width,
        "peak": peak,
        "source_gates": len(source),
        "materializations_and_cleanups": count,
        "nonclifford_gates_preserved": True,
    }
