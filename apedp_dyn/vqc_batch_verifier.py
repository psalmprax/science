"""Independent exact batch verification and source-bound repeated block oracle.

All transforms operate on integer coefficients. Dense cost remains exponential;
repeat reuse is only admitted for a proven tensor-product preparation followed
by an invertible linear bit transform. No optimized simulator imports.
"""

import hashlib
import json
from functools import lru_cache

from .vqc_exact_oracle import (
    E1,
    ZERO,
    DenseExact,
    Exact,
    add,
    check_gate,
    checked_paulis,
    conj,
    mul,
    neg,
    omega,
    scale,
)


def walsh(values):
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


def inverse_moments(moments):
    k = max(m.k for m in moments)
    a = walsh([scale(m.c, 1 << (k - m.k)) for m in moments])
    return [Exact(v, k + (len(a).bit_length() - 1)) for v in a]


def _masks(n, p):
    p = checked_paulis(n, p)
    x = sum(1 << q for q, s in p.items() if s in ("X", "Y"))
    z = sum(1 << q for q, s in p.items() if s in ("Z", "Y"))
    return x, z


def _terms(x, z, n):
    return [
        (q, "Y" if (x & z) >> q & 1 else "X" if x >> q & 1 else "Z")
        for q in range(n)
        if (x | z) >> q & 1
    ]


class DenseBatchOracle:
    """Immutable dense snapshot with a bounded exact Walsh correlation cache."""

    def __init__(self, oracle, max_cached_flips=16):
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

    def amplitude(self, i):
        if type(i) is not int or not 0 <= i < len(self._v):
            raise ValueError("basis")
        return self._v[i]

    def probability(self, i):
        self.amplitude(i)
        return self._prob[i]

    def basis_probabilities(self, indices):
        return [self.probability(i) for i in indices]

    def marginal(self, wires):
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

    def _walsh(self, x):
        return tuple(walsh([mul(conj(self._raw[i ^ x]), a) for i, a in enumerate(self._raw)]))

    def pauli_masks(self, x, z):
        if any(type(m) is not int or not 0 <= m < 1 << self.n for m in (x, z)):
            raise ValueError("mask")
        return Exact(self._spectrum(x)[z], 2 * self._k) * omega(2 * (x & z).bit_count())

    def pauli(self, p):
        return self.pauli_masks(*_masks(self.n, p))

    def pauli_batch(self, queries):
        return [self.pauli(p) for p in queries]

    def stats(self):
        c = self._spectrum.cache_info()
        return {
            "walsh_transforms": c.misses,
            "walsh_cache_hits": c.hits,
            "cached_flips": c.currsize,
            "dense_amplitudes": len(self._v),
        }


def _hash(v):
    return hashlib.sha256(json.dumps(v, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


class RepeatedLinearOracle:
    """Bind the whole circuit to explicit factor wires and a linear-output cut.

    Independent projection of every preparation gate, including P8 exponent,
    checks all local order and operands; each repeated local circuit solved
    once. The proof retains the physical wire assignment and linear row masks.
    """

    def __init__(self, n, source, cut, components):
        if type(n) is not int or not 1 <= n <= 4096:
            raise ValueError("width cap")
        if type(cut) is not int or not 0 <= cut <= len(source) <= 50000:
            raise ValueError("source/cut cap")
        self.n = n
        self._source = tuple(tuple(g) for g in source)
        self._blocks = []
        owner = {}
        local = {}
        projected = []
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

        def normal(width, g):
            op, w, p = check_gate(width, g)
            return (op, *w, p) if op == "P8" else (op, *w)

        for g in self._source[:cut]:
            op, w, p = check_gate(n, g)
            ids = {owner[q] for q in w}
            if len(ids) != 1:
                raise ValueError("cross-block prep")
            localg = (op, *(local[q] for q in w))
            projected[ids.pop()].append((*localg, p) if op == "P8" else localg)
        cache = {}
        for c, p in zip(components, projected, strict=False):
            w = tuple(c["wires"])
            actual = tuple(normal(len(w), g) for g in c["gates"])
            if actual != tuple(p):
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
        ops = []
        for g in self._source[cut:]:
            op, w, p = check_gate(n, g)
            if op not in ("CX", "CNOT", "SWAP"):
                raise ValueError("nonlinear output tail")
            ops.append((op, *w))

        def update(rows, gate):
            op, a, b = gate
            if op == "SWAP":
                rows[a], rows[b] = rows[b], rows[a]
            else:
                rows[b] ^= rows[a]

        for op in ops:
            update(self.forward, op)
        for op in reversed(ops):
            update(self.inverse, op)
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
    def _linear(rows, x):
        return sum(((r & x).bit_count() & 1) << i for i, r in enumerate(rows))

    @staticmethod
    def _local(w, x):
        return sum((x >> q & 1) << j for j, q in enumerate(w))

    def _check(self, x):
        if type(x) is not int or not 0 <= x < 1 << self.n:
            raise ValueError("index")

    def amplitude(self, i):
        self._check(i)
        i = self._linear(self.inverse, i)
        out = E1
        for w, o in self._blocks:
            out = out * o.amplitude(self._local(w, i))
        return out

    def probability(self, i):
        self._check(i)
        i = self._linear(self.inverse, i)
        out = E1
        for w, o in self._blocks:
            out = out * o.probability(self._local(w, i))
        return out

    def basis_probabilities(self, indices):
        return [self.probability(i) for i in indices]

    def pauli(self, p):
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

    def marginal(self, wires):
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

    def receipt(self):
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


def verify_monomial_suffix(n, source, prefix, suffix, queries, mapped):
    """Prove basis-only query transport, not amplitude/Pauli equivalence."""
    if type(n) is not int or not 1 <= n <= 4096:
        raise ValueError("width cap")
    if len(source) > 50000 or len(queries) > 65536:
        raise ValueError("query/gate cap")

    def normal(g):
        op, w, p = check_gate(n, g)
        return (op, *w, p) if op == "P8" else (op, *w)

    a = tuple(normal(g) for g in source)
    b = tuple(normal(g) for g in prefix)
    c = tuple(normal(g) for g in suffix)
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
        for op, *w in reversed(c):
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


def verify_reversible_synthesis(n, source, candidate):
    """Exhaustively certify bounded phase-free reversible permutations.

    Gates X/CX/CNOT/CCX/SWAP are exactly unitary permutation matrices;
    equality on every computational basis label implies coherent equality.
    No phase-bearing, measurement, or reset operation is admitted.
    """
    if type(n) is not int or not 1 <= n <= 8:
        raise ValueError("reversible synthesis width cap")
    if len(source) > 20000 or len(candidate) > 20000:
        raise ValueError("reversible synthesis gate cap")

    def checked(gates):
        out = []
        for g in gates:
            op, w, _p = check_gate(n, g)
            if op not in ("X", "CX", "CNOT", "CCX", "SWAP"):
                raise ValueError("non-permutation gate")
            out.append((op, *w))
        return out

    a, b = checked(source), checked(candidate)

    def apply(gates, x):
        for op, *w in gates:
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

    def counts(g):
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


def verify_reversible_window_splices(n, source, candidate, splices):
    """Independently verify bounded phase-free local windows of a mixed circuit."""
    if type(n) is not int or not 1 <= n <= 4096:
        raise ValueError("global width cap")
    if len(source) > 50000 or len(candidate) > 50000 or len(splices) > 50000:
        raise ValueError("window splice cap")

    def normal(g):
        op, w, p = check_gate(n, g)
        return (op, *w, p) if op == "P8" else (op, *w)

    a = [normal(g) for g in source]
    b = [normal(g) for g in candidate]
    at = 0
    out = []
    proofs = []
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
        src = []
        for g in a[start:end]:
            if g[0] not in ("X", "CX", "CNOT", "CCX", "SWAP"):
                raise ValueError("non-permutation source window")
            src.append((g[0], *(idx[q] for q in g[1:])))
        local = []
        for g in s["candidate"]:
            op, w, _p = check_gate(len(wires), g)
            if op not in ("X", "CX", "CNOT", "CCX", "SWAP"):
                raise ValueError("non-permutation candidate window")
            local.append((op, *w))
        proof = verify_reversible_synthesis(len(wires), src, local)
        proofs.append(proof)
        out.extend(a[at:start])
        out.extend((g[0], *(wires[i] for i in g[1:])) for g in local)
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
