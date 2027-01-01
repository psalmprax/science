"""Independent exact finite-domain proof checker for affine phase programs.

Enumerates all computational input assignments (bounded), tracks the linear
coefficient of each classical input bit and each fresh HMR outcome, and
requires zero measurement-dependent phase. Therefore no enumeration of
2**mask_width classical masks or HMR outcome histories is necessary.
Does not certify arbitrary non-monomial circuits or unbounded domains.
"""

from collections.abc import Iterable, Mapping

import numpy as np


def certify_phase(
    lines: Iterable[str], width: int, mask_width: int, legal: Mapping[int, int],
    *, max_width: int = 16,
) -> dict[str, object]:
    if not 1 <= width <= min(max_width, 18) or not 1 <= mask_width <= 4096 or not legal:
        raise ValueError("domain bound")
    if any(not 0 <= x < 1 << width or not 0 <= y < 1 << mask_width for x, y in legal.items()):
        raise ValueError("malformed legal-domain contract")
    instructions = [
        s.split()
        for s in lines
        if s.split() and s.split()[0] not in ("APPEND_TO_REGISTER", "REGISTER")
    ]
    qmax = max(
        (int(s[1:]) for g in instructions for s in g if s.startswith("q")), default=width - 1
    )
    if qmax > 128:
        raise ValueError("wire bound")
    n = 1 << width
    xs = np.arange(n, dtype=np.uint64)
    state: np.ndarray = np.zeros((max(qmax + 1, width), n), dtype=np.uint8)
    for j in range(width):
        state[j] = (xs >> j) & 1
    phase: np.ndarray = np.zeros(((mask_width + 63) // 64, n), dtype=np.uint64)
    const: np.ndarray = np.zeros(n, dtype=np.uint8)
    measurement: dict[int, np.ndarray] = {}
    count = 0

    def fail(reason: str, idx: int, **extra: object) -> dict[str, object]:
        return dict(status="REJECT_COUNTEREXAMPLE", reason=reason, input=int(idx), **extra)

    def first(a: np.ndarray) -> int:
        return int(np.flatnonzero(a)[0])

    for g in instructions:
        op = g[0]
        q = [int(s[1:]) for s in g[1:] if s.startswith("q")]
        b = int(g[-1][1:]) if g[-1].startswith("b") else None
        if any(a < 0 for a in q) or (b is not None and b < 0):
            raise ValueError("negative wire index")
        if op == "HMR":
            if len(q) != 1 or b is None or b < mask_width:
                raise ValueError("invalid HMR")
            if b in measurement and measurement[b].any():
                return fail("uncancelled prior measurement phase", first(measurement[b]))
            measurement[b] = state[q[0]].copy()
            state[q[0]] = 0
            count += 1
        elif op == "SWAP":
            if b is not None or len(q) != 2 or q[0] == q[1]:
                raise ValueError("invalid swap")
            state[q[0]], state[q[1]] = state[q[1]].copy(), state[q[0]].copy()
        elif op in ("X", "CX", "CCX"):
            if b is not None or len(q) != ("X", "CX", "CCX").index(op) + 1 or len(q) != len(set(q)):
                raise ValueError("unsupported controlled data gate")
            v: np.ndarray = np.ones(n, dtype=np.uint8)
            for a in q[:-1]:
                v &= state[a]
            state[q[-1]] ^= v
        elif op in ("NEG", "Z", "CZ", "CCZ"):
            if len(q) != ("NEG", "Z", "CZ", "CCZ").index(op) or len(q) != len(set(q)):
                raise ValueError("bad phase gate")
            v = np.ones(n, dtype=np.uint8)
            for a in q:
                v &= state[a]
            if b is None:
                const ^= v
            elif b < mask_width:
                phase[b // 64] ^= v.astype(np.uint64) << (b % 64)
            elif b in measurement:
                measurement[b] ^= v
            else:
                raise ValueError("undefined measurement")
        else:
            raise ValueError("unsupported gate " + op)
    for b, v in measurement.items():
        if v.any():
            return fail("uncancelled measurement phase", first(v), measurement_bit=b)
    for j in range(width):
        bad = state[j] != ((xs >> j) & 1)
        if bad.any():
            return fail("input not restored", first(bad), wire=j)
    for j in range(width, len(state)):
        if state[j].any():
            return fail("scratch not clean", first(state[j]), wire=j)
    for x, y in legal.items():
        if const[x]:
            return fail("unconditional phase", x, mask=0)
        actual = sum(int(phase[k, x]) << (64 * k) for k in range(len(phase)))
        diff = actual ^ y
        if diff:
            return fail("phase mismatch", x, mask=diff & -diff, expected_mask=y, actual_mask=actual)
    return {
        "status": "EXACT_LEGAL_PHASE_AND_ALL_INPUT_RESTORATION",
        "legal_inputs": len(legal),
        "restoration_inputs": n,
        "mask_bits": mask_width,
        "mask_assignments_per_input": 2**mask_width,
        "fresh_measurements": count,
        "qubits": len(state),
        "instructions": len(instructions),
    }
