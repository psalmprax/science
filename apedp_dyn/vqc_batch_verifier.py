"""Independent exact batch verification and source-bound repeated block oracle.

All transforms operate on integer coefficients. Dense cost remains exponential;
repeat reuse is only admitted for a proven tensor-product preparation followed
by an invertible linear bit transform. No optimized simulator imports.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import TypeAlias, TypedDict, cast

from .vqc_exact_oracle import (
    E1,
    ZERO,
    Coefficients,
    DenseExact,
    Exact,
    Gate,
    PauliTerms,
    add,
    check_gate,
    checked_paulis,
    conj,
    mul,
    neg,
    omega,
    scale,
)

_NormalGate: TypeAlias = tuple[str | int, ...]
_LinearGate: TypeAlias = tuple[str, int, int]


class Component(TypedDict):
    wires: Sequence[int]
    gates: Sequence[Gate]


class WindowSplice(TypedDict):
    start: int
    end: int
    wires: Sequence[int]
    candidate: Sequence[Gate]


class ReversibleProof(TypedDict):
    status: str
    n: int
    basis_labels_checked: int
    source_sha256: str
    candidate_sha256: str
    truth_sha256: str
    source_gates: int
    candidate_gates: int
    source_counts: dict[str, int]
    candidate_counts: dict[str, int]
    coherent_unitary_equality: bool
    absolute_phase_preserved: bool


def _normal_gate(width: int, gate: Gate) -> _NormalGate:
    op, wires, phase = check_gate(width, gate)
    if op == "P8":
        assert phase is not None
        return (op, *wires, phase)
    return (op, *wires)


def walsh(values: Iterable[Coefficients]) -> list[Coefficients]:
    """Unnormalized Walsh transform of four integer coefficients."""
    a = list(values)
    n = len(a)
    if n == 0 or n & (n - 1):
        raise ValueError("transform length")
    k = 1
    while k < n:
        for i in range(0, n, k * 2):
            for j in range(i, i + k):
                x, y = a[j], a[j + k]
                a[j], a[j + k] = add(x, y), add(x, neg(y))
        k *= 2
    return a


def inverse_moments(moments: Sequence[Exact]) -> list[Exact]:
    k = max(m.k for m in moments)
    a = walsh([scale(m.c, 1 << (k - m.k)) for m in moments])
    return [Exact(v, k + (len(a).bit_length() - 1)) for v in a]


def _masks(n: int, p: PauliTerms) -> tuple[int, int]:
    checked = checked_paulis(n, p)
    x = sum(1 << q for q, s in checked.items() if s in ("X", "Y"))
    z = sum(1 << q for q, s in checked.items() if s in ("Z", "Y"))
    return x, z


def _terms(x: int, z: int, n: int) -> list[tuple[int, str]]:
    return [
        (q, "Y" if (x & z) >> q & 1 else "X" if x >> q & 1 else "Z")
        for q in range(n)
        if (x | z) >> q & 1
    ]


class DenseBatchOracle:
    """Immutable dense snapshot with a bounded exact Walsh correlation cache."""

    def __init__(self, oracle: DenseExact, max_cached_flips: int = 16) -> None:
        if not isinstance(oracle, DenseExact):
            raise ValueError("dense oracle required")
        if type(max_cached_flips) is not int or not 1 <= max_cached_flips <= 64:
            raise ValueError("cache cap")
        self.n = oracle.n
        self._v = tuple(oracle.v)
        self._k = max(a.k for a in self._v)
        self._raw = tuple(scale(a.c, 1 << (self._k - a.k)) for a in self._v)
        self._prob = tuple(Exact(mul(a, conj(a)), 2 * self._k) for a in self._raw)
        self._spectrum = lru_cache(maxsize=max_cached_flips)(self._walsh)

    def amplitude(self, i: int) -> Exact:
        if type(i) is not int or not 0 <= i < len(self._v):
            raise ValueError("basis")
        return self._v[i]

    def probability(self, i: int) -> Exact:
        self.amplitude(i)
        return self._prob[i]

    def basis_probabilities(self, indices: Iterable[int]) -> list[Exact]:
        return [self.probability(i) for i in indices]

    def marginal(self, wires: Sequence[int]) -> list[Exact]:
        if len(set(wires)) != len(wires) or any(
            type(q) is not int or not 0 <= q < self.n for q in wires
        ):
            raise ValueError("wires")
        out = [ZERO] * (1 << len(wires))
        den = 2 * self._k
        for i, p in enumerate(self._prob):
            j = sum((i >> q & 1) << r for r, q in enumerate(wires))
            out[j] = add(out[j], scale(p.c, 1 << (den - p.k)))
        return [Exact(v, den) for v in out]

    def _walsh(self, x: int) -> tuple[Coefficients, ...]:
        return tuple(walsh([mul(conj(self._raw[i ^ x]), a) for i, a in enumerate(self._raw)]))

    def pauli_masks(self, x: int, z: int) -> Exact:
        if any(type(m) is not int or not 0 <= m < 1 << self.n for m in (x, z)):
            raise ValueError("mask")
        return Exact(self._spectrum(x)[z], 2 * self._k) * omega(2 * (x & z).bit_count())

    def pauli(self, p: PauliTerms) -> Exact:
        return self.pauli_masks(*_masks(self.n, p))

    def pauli_batch(self, queries: Iterable[PauliTerms]) -> list[Exact]:
        return [self.pauli(p) for p in queries]

    def stats(self) -> dict[str, int | None]:
        c = self._spectrum.cache_info()
        return {
            "walsh_transforms": c.misses,
            "walsh_cache_hits": c.hits,
            "cached_flips": c.currsize,
            "dense_amplitudes": len(self._v),
        }


def _hash(v: object) -> str:
    return hashlib.sha256(json.dumps(v, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


class RepeatedLinearOracle:
    """Bind the whole circuit to explicit factor wires and a linear-output cut.

    Independent projection of every preparation gate, including P8 exponent,
    checks all local order and operands; each repeated local circuit solved
    once. The proof retains the physical wire assignment and linear row masks.
    """

    def __init__(self, n: int, source: Sequence[Gate], cut: int, components: Sequence[Component]) -> None:
        if type(n) is not int or not 1 <= n <= 4096:
            raise ValueError("width cap")
        if type(cut) is not int or not 0 <= cut <= len(source) <= 50000:
            raise ValueError("source/cut cap")
        self.n = n
        self._source = tuple(tuple(g) for g in source)
        self._blocks: list[tuple[tuple[int, ...], DenseBatchOracle]] = []
        owner: dict[int, int] = {}
        local: dict[int, int] = {}
        projected: list[list[_NormalGate]] = []
        if len(components) > 4096:
            raise ValueError("component cap")
        for i, c in enumerate(components):
            if not isinstance(c, dict) or set(c) != {"wires", "gates"}:
                raise ValueError("component schema")
            w = tuple(c["wires"])
            if not 1 <= len(w) <= 8:
                raise ValueError("block width cap")
            for j, q in enumerate(w):
                if type(q) is not int or not 0 <= q < n or q in owner:
                    raise ValueError("wire partition")
                owner[q] = i
                local[q] = j
            projected.append([])
        if len(owner) != n:
            raise ValueError("incomplete partition")

        for g in self._source[:cut]:
            op, w, p = check_gate(n, g)
            ids = {owner[q] for q in w}
            if len(ids) != 1:
                raise ValueError("cross-block prep")
            localg: _NormalGate = (op, *(local[q] for q in w))
            projected[ids.pop()].append((*localg, cast(int, p)) if op == "P8" else localg)
        cache: dict[tuple[int, tuple[_NormalGate, ...]], DenseBatchOracle] = {}
        for c, projected_gates in zip(components, projected, strict=False):
            w = tuple(c["wires"])
            actual = tuple(_normal_gate(len(w), g) for g in c["gates"])
            if actual != tuple(projected_gates):
                raise ValueError("local projection/order mismatch")
            key = (len(w), actual)
            if key not in cache:
                d = DenseExact(len(w)).run(actual)
                if d.norm() != E1:
                    raise ArithmeticError("block norm")
                cache[key] = DenseBatchOracle(d, max_cached_flips=8)
            self._blocks.append((w, cache[key]))
        self.forward = [1 << i for i in range(n)]
        self.inverse = [1 << i for i in range(n)]
        ops: list[_LinearGate] = []
        for g in self._source[cut:]:
            op, w, p = check_gate(n, g)
            if op not in ("CX", "CNOT", "SWAP"):
                raise ValueError("nonlinear output tail")
            ops.append((op, w[0], w[1]))

        def update(rows: list[int], gate: _LinearGate) -> None:
            op, a, b = gate
            if op == "SWAP":
                rows[a], rows[b] = rows[b], rows[a]
            else:
                rows[b] ^= rows[a]

        for linear_gate in ops:
            update(self.forward, linear_gate)
        for linear_gate in reversed(ops):
            update(self.inverse, linear_gate)
        for q, r in enumerate(self.inverse):
            f = 0
            while r:
                low = r & -r
                f ^= self.forward[low.bit_length() - 1]
                r ^= low
            if f != 1 << q:
                raise ArithmeticError("linear inverse proof")
        self._unique = len(cache)
        self._bind = _hash({"n": n, "source": self._source, "cut": cut, "components": components})

    @staticmethod
    def _linear(rows: Sequence[int], x: int) -> int:
        return sum(((r & x).bit_count() & 1) << i for i, r in enumerate(rows))

    @staticmethod
    def _local(w: Sequence[int], x: int) -> int:
        return sum((x >> q & 1) << j for j, q in enumerate(w))

    def _check(self, x: int) -> None:
        if type(x) is not int or not 0 <= x < 1 << self.n:
            raise ValueError("index")

    def amplitude(self, i: int) -> Exact:
        self._check(i)
        i = self._linear(self.inverse, i)
        out = E1
        for w, o in self._blocks:
            out = out * o.amplitude(self._local(w, i))
        return out

    def probability(self, i: int) -> Exact:
        self._check(i)
        i = self._linear(self.inverse, i)
        out = E1
        for w, o in self._blocks:
            out = out * o.probability(self._local(w, i))
        return out

    def basis_probabilities(self, indices: Iterable[int]) -> list[Exact]:
        return [self.probability(i) for i in indices]

    def pauli(self, p: PauliTerms) -> Exact:
        x, z = _masks(self.n, p)
        xi = self._linear(self.inverse, x)
        zi = 0
        for q in range(self.n):
            if z >> q & 1:
                zi ^= self.forward[q]
        out = omega(2 * ((x & z).bit_count() - (xi & zi).bit_count()))
        for w, o in self._blocks:
            out = out * o.pauli_masks(self._local(w, xi), self._local(w, zi))
        return out

    def marginal(self, wires: Sequence[int]) -> list[Exact]:
        if (
            len(wires) > 12
            or len(set(wires)) != len(wires)
            or any(type(q) is not int or not 0 <= q < self.n for q in wires)
        ):
            raise ValueError("output cap/wires")
        moments = [
            self.pauli([(q, "Z") for j, q in enumerate(wires) if k >> j & 1])
            for k in range(1 << len(wires))
        ]
        return inverse_moments(moments)

    def receipt(self) -> dict[str, object]:
        return {
            "schema": "apedp.repeat-linear-exact/v1",
            "bound_source_sha256": self._bind,
            "width": self.n,
            "blocks": len(self._blocks),
            "distinct_dense_solves": self._unique,
            "reused_blocks": len(self._blocks) - self._unique,
            "forward_rows": self.forward[:],
            "inverse_rows": self.inverse[:],
            "phase_exact": True,
            "arbitrary_large_states": False,
        }


def verify_monomial_suffix(
    n: int, source: Sequence[Gate], prefix: Sequence[Gate], suffix: Sequence[Gate],
    queries: Sequence[int], mapped: Sequence[int],
) -> dict[str, object]:
    """Prove basis-only query transport, not amplitude/Pauli equivalence."""
    if type(n) is not int or not 1 <= n <= 4096:
        raise ValueError("width cap")
    if len(source) > 50000 or len(queries) > 65536:
        raise ValueError("query/gate cap")

    a = tuple(_normal_gate(n, g) for g in source)
    b = tuple(_normal_gate(n, g) for g in prefix)
    c = tuple(_normal_gate(n, g) for g in suffix)
    if a != b + c:
        raise ValueError("source split mismatch")
    if any(
        g[0]
        not in (
            "X",
            "Y",
            "Z",
            "S",
            "SDG",
            "T",
            "TDG",
            "P8",
            "CX",
            "CNOT",
            "CZ",
            "CCX",
            "CCZ",
            "SWAP",
        )
        for g in c
    ):
        raise ValueError("nonmonomial suffix")
    expected = []
    for x in queries:
        if type(x) is not int or not 0 <= x < 1 << n:
            raise ValueError("basis")
        for gate in reversed(c):
            op, w = gate[0], cast(tuple[int, ...], gate[1:])
            if op in ("X", "Y"):
                x ^= 1 << w[0]
            elif op in ("CX", "CNOT", "CCX"):
                if all(x >> q & 1 for q in w[:-1]):
                    x ^= 1 << w[-1]
            elif op == "SWAP":
                u, v = w
                if (x >> u & 1) != (x >> v & 1):
                    x ^= (1 << u) | (1 << v)
        expected.append(x)
    if expected != list(mapped) or any(type(x) is not int for x in mapped):
        raise ValueError("basis transport mismatch")
    return {
        "status": "EXACT_BASIS_ONLY_MONOMIAL_SUFFIX",
        "source_sha256": _hash(a),
        "queries_sha256": _hash([list(queries), expected]),
        "suffix_gates": len(c),
        "queries": len(expected),
        "amplitude_phase_preserved": False,
    }


def verify_reversible_synthesis(n: int, source: Sequence[Gate], candidate: Sequence[Gate]) -> ReversibleProof:
    """Exhaustively certify bounded phase-free reversible permutations.

    Gates X/CX/CNOT/CCX/SWAP are exactly unitary permutation matrices;
    equality on every computational basis label implies coherent equality.
    No phase-bearing, measurement, or reset operation is admitted.
    """
    if type(n) is not int or not 1 <= n <= 8:
        raise ValueError("reversible synthesis width cap")
    if len(source) > 20000 or len(candidate) > 20000:
        raise ValueError("reversible synthesis gate cap")

    def checked(gates: Sequence[Gate]) -> list[_NormalGate]:
        out: list[_NormalGate] = []
        for g in gates:
            op, w, _p = check_gate(n, g)
            if op not in ("X", "CX", "CNOT", "CCX", "SWAP"):
                raise ValueError("non-permutation gate")
            out.append((op, *w))
        return out

    a, b = checked(source), checked(candidate)

    def apply(gates: Sequence[_NormalGate], x: int) -> int:
        for gate in gates:
            op, w = gate[0], cast(tuple[int, ...], gate[1:])
            if op == "SWAP":
                u, v = w
                if (x >> u & 1) != (x >> v & 1):
                    x ^= (1 << u) | (1 << v)
            elif all(x >> q & 1 for q in w[:-1]):
                x ^= 1 << w[-1]
        return x

    truth = []
    for x in range(1 << n):
        y, z = apply(a, x), apply(b, x)
        if y != z:
            raise ValueError(f"basis permutation mismatch at {x}")
        truth.append(y)
    if len(set(truth)) != 1 << n:
        raise ArithmeticError("non-bijective reversible map")

    def counts(g: Sequence[_NormalGate]) -> dict[str, int]:
        return {op: sum(x[0] == op for x in g) for op in ("X", "CX", "CNOT", "CCX", "SWAP")}

    return {
        "status": "EXACT_PHASE_FREE_REVERSIBLE_PERMUTATION",
        "n": n,
        "basis_labels_checked": 1 << n,
        "source_sha256": _hash(a),
        "candidate_sha256": _hash(b),
        "truth_sha256": _hash(truth),
        "source_gates": len(a),
        "candidate_gates": len(b),
        "source_counts": counts(a),
        "candidate_counts": counts(b),
        "coherent_unitary_equality": True,
        "absolute_phase_preserved": True,
    }


def verify_reversible_window_splices(
    n: int, source: Sequence[Gate], candidate: Sequence[Gate], splices: Sequence[WindowSplice],
) -> dict[str, object]:
    """Independently verify bounded phase-free local windows of a mixed circuit."""
    if type(n) is not int or not 1 <= n <= 4096:
        raise ValueError("global width cap")
    if len(source) > 50000 or len(candidate) > 50000 or len(splices) > 50000:
        raise ValueError("window splice cap")

    a = [_normal_gate(n, g) for g in source]
    b = [_normal_gate(n, g) for g in candidate]
    at = 0
    out: list[_NormalGate] = []
    proofs: list[ReversibleProof] = []
    for s in splices:
        if not isinstance(s, dict) or set(s) != {"start", "end", "wires", "candidate"}:
            raise ValueError("splice schema")
        start, end = s["start"], s["end"]
        wires = tuple(s["wires"])
        if any(type(x) is not int for x in (start, end)) or not at <= start < end <= len(a):
            raise ValueError("splice order/bounds")
        if (
            not 1 <= len(wires) <= 8
            or len(set(wires)) != len(wires)
            or any(type(q) is not int or not 0 <= q < n for q in wires)
        ):
            raise ValueError("splice wires")
        support = {q for g in a[start:end] for q in g[1:]}
        if support != set(wires):
            raise ValueError("splice support mismatch")
        idx = {q: i for i, q in enumerate(wires)}
        src: list[_NormalGate] = []
        for g in a[start:end]:
            if g[0] not in ("X", "CX", "CNOT", "CCX", "SWAP"):
                raise ValueError("non-permutation source window")
            src.append((g[0], *(idx[q] for q in cast(tuple[int, ...], g[1:]))))
        local: list[_NormalGate] = []
        for gate in s["candidate"]:
            op, w, _p = check_gate(len(wires), gate)
            if op not in ("X", "CX", "CNOT", "CCX", "SWAP"):
                raise ValueError("non-permutation candidate window")
            local.append((op, *w))
        proof = verify_reversible_synthesis(len(wires), src, local)
        proofs.append(proof)
        out.extend(a[at:start])
        out.extend((g[0], *(wires[i] for i in cast(tuple[int, ...], g[1:]))) for g in local)
        at = end
    out.extend(a[at:])
    if out != b:
        raise ValueError("global splice reconstruction mismatch")
    return {
        "status": "EXACT_PHASE_FREE_LOCAL_WINDOW_SPLICES",
        "n": n,
        "source_sha256": _hash(a),
        "candidate_sha256": _hash(b),
        "window_count": len(proofs),
        "basis_labels_checked": sum(p["basis_labels_checked"] for p in proofs),
        "window_proofs": proofs,
        "coherent_unitary_equality": True,
        "absolute_phase_preserved": True,
        "source_gates": len(a),
        "candidate_gates": len(b),
    }
