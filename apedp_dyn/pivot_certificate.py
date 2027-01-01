"""Compositional exact proof for classical-mask pivot phase blocks.

Enumerate local classical masks; propagate linear combinations of data
bits, and accumulate only terms of the form prefix*last*linear_form.
This proves all quantum basis assignments including arbitrary data,
without enumerating them. Check the actual emitted instruction stream,
then lower the certified block to its equivalent phase specification.
"""

from collections.abc import Sequence
from functools import lru_cache
from typing import TypedDict


class Macro(TypedDict):
    start: int
    end: int
    flags: Sequence[int]
    data: Sequence[int]
    masks: Sequence[int]
    temp: int


@lru_cache(maxsize=256)
def _check(program: tuple[tuple[str, ...], ...], n: int) -> int:
    # Normalized q0,q1 are flag controls, q2.. are data; b0..b(n-1)
    # are mask inputs, bn is temporary classical storage.
    if not program or program[0] != ("BIT_STORE0", f"b{n}"):
        raise ValueError("macro must initialize its private classical bit")
    for mask in range(1 << n):
        data = [1 << i for i in range(n)]
        bits = [(mask >> i) & 1 for i in range(n)] + [0]
        stack = [True]
        phase = 0
        for g in program:
            op = g[0]
            if op == "PUSH_CONDITION":
                if len(g) != 3 or g[1] != "if":
                    raise ValueError("invalid condition")
                stack.append(stack[-1] and bool(bits[int(g[2][1:])]))
                continue
            if op == "POP_CONDITION":
                if len(stack) == 1:
                    raise ValueError("unbalanced condition")
                stack.pop()
                continue
            if not stack[-1]:
                continue
            if "if" in g and not bits[int(g[-1][1:])]:
                continue
            if op in ("BIT_STORE0", "BIT_STORE1"):
                if int(g[1][1:]) != n:
                    raise ValueError("writes mask")
                bits[n] = int(op[-1])
            elif op == "CX":
                a, b = (int(s[1:]) - 2 for s in g[1:3])
                if not 0 <= a < n or not 0 <= b < n or a == b:
                    raise ValueError("invalid pivot data")
                data[b] ^= data[a]
            elif op == "CCZ":
                a, b, c = (int(s[1:]) for s in g[1:4])
                if sorted((a, b)) != [0, 1] or not 2 <= c < n + 2:
                    raise ValueError("invalid terminal phase")
                phase ^= data[c - 2]
            else:
                raise ValueError("unsupported pivot gate")
        if len(stack) != 1 or data != [1 << i for i in range(n)] or phase != mask:
            raise ValueError(f"pivot counterexample mask={mask}, phase={phase}, data={data}")
    return 1 << n


def lower_macros(lines: Sequence[str], macros: Sequence[Macro], mask_width: int) -> tuple[list[str], dict[str, int | str]]:
    """Check all declared blocks, reject undeclared or malformed commands."""
    out: list[str] = []
    cursor = 0
    count = 0
    assignments = 0
    temp_wires = set()
    for block in macros:
        start, end = block["start"], block["end"]
        flags = tuple(block["flags"])
        q = tuple(block["data"])
        b = tuple(block["masks"])
        tmp = block["temp"]
        if (
            not cursor <= start < end <= len(lines)
            or len(flags) != 2
            or len(q) != len(b)
            or not q
            or len(q) > 16
        ):
            raise ValueError("invalid macro geometry")
        if len(set(flags + q)) != len(flags) + len(q) or len({*b, tmp}) != len(b) + 1:
            raise ValueError("aliased macro")
        if tmp < mask_width or any(not 0 <= v < mask_width for v in b):
            raise ValueError("mask boundary")
        temp_wires.add(f"b{tmp}")
        qm = {f"q{v}": f"q{i}" for i, v in enumerate(flags + q)}
        bm = {f"b{v}": f"b{i}" for i, v in enumerate((*b, tmp))}
        norm = []
        for line in lines[start:end]:
            g = line.split()
            norm.append(
                tuple(qm[s] if s.startswith("q") else bm[s] if s.startswith("b") else s for s in g)
            )
        for command in norm:
            op = command[0]
            sizes = {
                "BIT_STORE0": 2,
                "BIT_STORE1": 2,
                "CX": 3,
                "CCZ": 4,
                "PUSH_CONDITION": 1,
                "POP_CONDITION": 1,
            }
            if op not in sizes:
                raise ValueError("unsupported macro command")
            base = sizes[op]
            cond = len(command) == base + 2 and command[-2] == "if" and command[-1].startswith("b")
            if (
                not (len(command) == base or cond)
                or (op == "PUSH_CONDITION" and not cond)
                or (op == "POP_CONDITION" and cond)
            ):
                raise ValueError("malformed macro command")
        assignments += _check(tuple(norm), len(q))
        count += 1
        out += lines[cursor:start]
        out.extend(f"CCZ q{flags[0]} q{flags[1]} q{x} if b{y}" for x, y in zip(q, b, strict=False))
        cursor = end
    out += lines[cursor:]
    # The temporary is private to macros; no out-of-block operation may read it.
    if any(temp_wires.intersection(s.split()) for s in out):
        raise ValueError("macro temp escapes")
    return out, {
        "macros": count,
        "local_mask_assignments_symbolically_proved": assignments,
        "method": "exact linear data-form propagation",
    }
