"""Independent exact Clifford+T reference and analytic structured VQC families.

Amplitude ring: (a+b sqrt(2)) + i(c+d sqrt(2)), over 2**k.
Little-endian physical wires. Dense reference is intentionally exponential and
capped, with no compression or proposer imports. Large closed-form families
are separate, not a general quantum-computation speedup.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

ZERO = (0, 0, 0, 0)
ONE = (1, 0, 0, 0)
IMAGINARY_UNIT = (0, 0, 1, 0)
SQRT2 = (0, 1, 0, 0)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=False))


def neg(a):
    return tuple(-x for x in a)


def scale(a, k):
    return tuple(x * k for x in a)


def conj(a):
    return (a[0], a[1], -a[2], -a[3])


def mul(a, b):
    """Integer ring multiplication; no floating point."""
    x, y, z, w = a
    e, f, g, h = b
    return (
        x * e + 2 * y * f - z * g - 2 * w * h,
        x * f + y * e - z * h - w * g,
        x * g + 2 * y * h + z * e + 2 * w * f,
        x * h + y * g + z * f + w * e,
    )


@dataclass(frozen=True)
class Exact:
    c: tuple[int, int, int, int]
    k: int = 0

    def __post_init__(self):
        if (
            len(self.c) != 4
            or any(type(v) is not int for v in self.c)
            or type(self.k) is not int
            or self.k < 0
        ):
            raise ValueError("ring element")
        c, k = self.c, self.k
        if c == ZERO:
            k = 0
        else:
            while k and all(v % 2 == 0 for v in c):
                c = tuple(v // 2 for v in c)
                k -= 1
        object.__setattr__(self, "c", c)
        object.__setattr__(self, "k", k)

    def __add__(self, b):
        k = max(self.k, b.k)
        return Exact(add(scale(self.c, 1 << (k - self.k)), scale(b.c, 1 << (k - b.k))), k)

    def __mul__(self, b):
        return Exact(mul(self.c, b.c), self.k + b.k)

    def conj(self):
        return Exact(conj(self.c), self.k)

    def half(self):
        return Exact(self.c, self.k + 1)

    def complex(self):
        return complex(self.c[0] + self.c[1] * sqrt(2), self.c[2] + self.c[3] * sqrt(2)) / (
            2**self.k
        )

    def as_json(self):
        return {"coefficients": list(self.c), "denominator_power_two": self.k}


E0 = Exact(ZERO)
E1 = Exact(ONE)
EINV_SQRT2 = Exact(SQRT2, 1)
EOMEGA = Exact((0, 1, 0, 1), 1)


def omega(k):
    if type(k) is not int:
        raise ValueError("phase exponent")
    k %= 8
    out = E1
    for _ in range(k):
        out = out * EOMEGA
    return out


def inv_sqrt_power(n):
    if type(n) is not int or n < 0:
        raise ValueError("power")
    return Exact(SQRT2, (n + 1) // 2) if n % 2 else Exact(ONE, n // 2)


_GATE_ARITY = {
    "H": 1,
    "X": 1,
    "Y": 1,
    "Z": 1,
    "S": 1,
    "SDG": 1,
    "T": 1,
    "TDG": 1,
    "CX": 2,
    "CNOT": 2,
    "CZ": 2,
    "SWAP": 2,
    "CCX": 3,
    "CCZ": 3,
}


def check_gate(n, g):
    if not isinstance(g, (tuple, list)) or not g or not isinstance(g[0], str):
        raise ValueError("gate record")
    op = g[0].upper()
    if op == "P8":
        if len(g) != 3 or type(g[2]) is not int:
            raise ValueError("P8 is diag(1, exp(i pi k/4))")
        wires = (g[1],)
        phase = g[2] % 8
    else:
        if op not in _GATE_ARITY or len(g) != _GATE_ARITY[op] + 1:
            raise ValueError("unsupported gate or arity")
        wires = tuple(g[1:])
        phase = None
    if len(set(wires)) != len(wires) or any(type(q) is not int or not 0 <= q < n for q in wires):
        raise ValueError("wire bounds or alias")
    return op, wires, phase


def checked_paulis(n, paulis):
    p = {}
    for q, s in paulis:
        if type(q) is not int or not 0 <= q < n or q in p or s not in ("X", "Y", "Z", "I"):
            raise ValueError("Pauli record")
        p[q] = s
    return p


class DenseExact:
    """Full 2**n vector: bounded independent reference, not production backend."""

    MAX_QUBITS = 14
    MAX_GATES = 2000

    def __init__(self, n, initial_basis=0):
        if type(n) is not int or not 0 <= n <= self.MAX_QUBITS:
            raise ValueError("dense exact qubit cap")
        if type(initial_basis) is not int or not 0 <= initial_basis < 1 << n:
            raise ValueError("basis")
        self.n = n
        self.v = [E0] * (1 << n)
        self.v[initial_basis] = E1
        self.gates = 0

    def apply(self, g):
        if self.gates >= self.MAX_GATES:
            raise ValueError("dense exact gate cap")
        op, w, phase = check_gate(self.n, g)
        self.gates += 1
        q = w[-1]
        bit = 1 << q
        if op == "H":
            for i, a in enumerate(self.v):
                if not i & bit:
                    b = self.v[i | bit]
                    self.v[i] = (a + b) * EINV_SQRT2
                    self.v[i | bit] = (a + Exact(neg(b.c), b.k)) * EINV_SQRT2
            return self
        if op in ("X", "Y", "CX", "CNOT", "CCX"):
            ctrl = sum(1 << j for j in w[:-1])
            for i, a in enumerate(self.v):
                if not i & bit and i & ctrl == ctrl:
                    b = self.v[i | bit]
                    if op == "Y":
                        self.v[i] = b * Exact((0, 0, -1, 0))
                        self.v[i | bit] = a * Exact(IMAGINARY_UNIT)
                    else:
                        self.v[i], self.v[i | bit] = b, a
            return self
        if op == "SWAP":
            a, b = (1 << j for j in w)
            for i, v in enumerate(self.v):
                if i & a and not i & b:
                    j = i ^ a ^ b
                    self.v[i], self.v[j] = self.v[j], v
            return self
        k = {"Z": 4, "S": 2, "SDG": 6, "T": 1, "TDG": 7, "CZ": 4, "CCZ": 4}.get(op, phase)
        if k is None:
            raise ValueError("unhandled gate")
        mask = sum(1 << j for j in w)
        p = omega(k)
        for i, v in enumerate(self.v):
            if i & mask == mask:
                self.v[i] = v * p
        return self

    def run(self, circuit):
        for g in circuit:
            self.apply(g)
        return self

    def amplitude(self, basis):
        if type(basis) is not int or not 0 <= basis < len(self.v):
            raise ValueError("basis")
        return self.v[basis]

    def norm(self):
        out = E0
        for a in self.v:
            out = out + a.conj() * a
        return out

    def probability(self, basis):
        a = self.amplitude(basis)
        return a * a.conj()

    def marginal(self, wires):
        if (
            len(wires) > self.n
            or len(set(wires)) != len(wires)
            or any(type(q) is not int or not 0 <= q < self.n for q in wires)
        ):
            raise ValueError("marginal wires")
        out = [E0] * (1 << len(wires))
        for i, a in enumerate(self.v):
            j = sum((i >> q & 1) << k for k, q in enumerate(wires))
            out[j] = out[j] + a.conj() * a
        return out

    def pauli(self, paulis):
        p = checked_paulis(self.n, paulis)
        flip = sum(1 << q for q, s in p.items() if s in ("X", "Y"))
        sign = sum(1 << q for q, s in p.items() if s in ("Z", "Y"))
        ny = sum(s == "Y" for s in p.values())
        out = E0
        for i, a in enumerate(self.v):
            out = out + self.v[i ^ flip].conj() * a * omega(
                2 * ny + 4 * ((i & sign).bit_count() % 2)
            )
        return out

    def resources(self):
        return {
            "dense_amplitudes": len(self.v),
            "gate_count": self.gates,
            "nonzero_support": sum(x != E0 for x in self.v),
            "maximum_denominator_power_two": max(x.k for x in self.v),
            "complex128_equivalent_bytes": 16 * len(self.v),
            "actual_python_memory_not_measured": True,
        }


class DiagonalGraphOracle:
    """Closed-form full-support phase graph (uniform |+> plus CZ and P8).

    Amplitude/marginal/Pauli query costs polynomial for this restricted family.
    Full state count remains 2**n; does not execute arbitrary H after phases.
    """

    def __init__(self, n, edges, phases):
        if type(n) is not int or not 1 <= n <= 4096:
            raise ValueError("graph width cap")
        if len(phases) != n or any(type(k) is not int for k in phases):
            raise ValueError("phases")
        self.n = n
        self.phases = tuple(k % 8 for k in phases)
        z = set()
        for a, b in edges:
            if (
                type(a) is not int
                or type(b) is not int
                or not 0 <= a < n
                or not 0 <= b < n
                or a == b
            ):
                raise ValueError("edge")
            e = tuple(sorted((a, b)))
            if e in z:
                z.remove(e)
            else:
                z.add(e)
        self.edges = tuple(sorted(z))

    def circuit(self):
        return (
            [["H", q] for q in range(self.n)]
            + [["CZ", a, b] for a, b in self.edges]
            + [["P8", q, k] for q, k in enumerate(self.phases) if k]
        )

    def amplitude(self, x):
        if type(x) is not int or not 0 <= x < 1 << self.n:
            raise ValueError("basis")
        phase = sum(k for q, k in enumerate(self.phases) if x >> q & 1) + 4 * sum(
            (x >> a & 1) and (x >> b & 1) for a, b in self.edges
        )
        return inv_sqrt_power(self.n) * omega(phase)

    def marginal(self, wires):
        if (
            len(wires) > 16
            or len(set(wires)) != len(wires)
            or any(type(q) is not int or not 0 <= q < self.n for q in wires)
        ):
            raise ValueError("marginal output cap")
        return [Exact(ONE, len(wires))] * (1 << len(wires))

    def pauli(self, paulis):
        p = checked_paulis(self.n, paulis)
        flip = {q for q, s in p.items() if s in ("X", "Y")}
        c = 2 * sum(s == "Y" for s in p.values())
        coef = [0] * self.n
        for q, s in p.items():
            if s in ("Y", "Z"):
                coef[q] += 4
        for q in flip:
            c -= self.phases[q]
            coef[q] += 2 * self.phases[q]
        for a, b in self.edges:
            if a in flip and b in flip:
                c += 4
            if a in flip:
                coef[b] += 4
            if b in flip:
                coef[a] += 4
        out = omega(c)
        # Uniform average over the independently varying x_i.
        for k in coef:
            out = out * (E1 + omega(k)).half()
        return out


class GHZOracle:
    """Two-support entangled cat state with arbitrary relative omega phase."""

    def __init__(self, n, phase):
        if type(n) is not int or not 2 <= n <= 4096 or type(phase) is not int:
            raise ValueError("GHZ")
        self.n = n
        self.phase = phase % 8

    def circuit(self):
        return (
            [["H", 0]] + [["CX", 0, q] for q in range(1, self.n)] + [["P8", self.n - 1, self.phase]]
        )

    def amplitude(self, basis):
        if type(basis) is not int or not 0 <= basis < 1 << self.n:
            raise ValueError("basis")
        if basis == 0:
            return EINV_SQRT2
        if basis == (1 << self.n) - 1:
            return EINV_SQRT2 * omega(self.phase)
        return E0

    def pauli(self, paulis):
        p = checked_paulis(self.n, paulis)
        flip = {q for q, s in p.items() if s in ("X", "Y")}
        if flip and len(flip) != self.n:
            return E0
        ny = sum(s == "Y" for s in p.values())
        nz = sum(s in ("Y", "Z") for s in p.values())
        if not flip:
            return (E1 + omega(4 * nz)).half()
        return (omega(2 * ny - self.phase) + omega(2 * ny + 4 * nz + self.phase)).half()

    def marginal(self, wires):
        if (
            len(wires) > 16
            or len(set(wires)) != len(wires)
            or any(type(q) is not int or not 0 <= q < self.n for q in wires)
        ):
            raise ValueError("marginal")
        if not wires:
            return [E1]
        r = [E0] * (1 << len(wires))
        r[0] = r[-1] = E1.half()
        return r


class ProductBlocksOracle:
    """Tensor product of independent disjoint small-circuit blocks.

    Each block is solved by the dense exact reference; larger query answers
    factor algebraically. No interaction between blocks is admitted here.
    """

    def __init__(self, blocks):
        if not blocks:
            raise ValueError("empty blocks")
        self.blocks = []
        self.n = 0
        self._circuit = []
        for n, gates in blocks:
            if type(n) is not int or not 1 <= n <= 8:
                raise ValueError("block cap")
            if self.n + n > 4096:
                raise ValueError("block width cap")
            oracle = DenseExact(n).run(gates)
            off = self.n
            if oracle.norm() != E1:
                raise ArithmeticError("block norm")
            self.blocks.append((off, oracle))
            self.n += n
            for g in gates:
                op, w, k = check_gate(n, g)
                self._circuit.append(
                    [op, *[off + q for q in w], k] if op == "P8" else [op, *[off + q for q in w]]
                )

    def circuit(self):
        return self._circuit[:]

    def amplitude(self, basis):
        if type(basis) is not int or not 0 <= basis < 1 << self.n:
            raise ValueError("basis")
        out = E1
        for off, s in self.blocks:
            out = out * s.amplitude((basis >> off) & ((1 << s.n) - 1))
        return out

    def pauli(self, paulis):
        p = checked_paulis(self.n, paulis)
        out = E1
        for off, s in self.blocks:
            out = out * s.pauli([(q - off, k) for q, k in p.items() if off <= q < off + s.n])
        return out

    def marginal(self, wires):
        if len(wires) > 16:
            raise ValueError("marginal output cap")
        if len(set(wires)) != len(wires) or any(
            type(q) is not int or not 0 <= q < self.n for q in wires
        ):
            raise ValueError("marginal wires")
        out = [E1] * (1 << len(wires))
        for off, s in self.blocks:
            local = [q - off for q in wires if off <= q < off + s.n]
            idx = [i for i, q in enumerate(wires) if off <= q < off + s.n]
            m = s.marginal(local)
            for i, a in enumerate(out):
                out[i] = a * m[sum((i >> q & 1) << j for j, q in enumerate(idx))]
        return out


def cyclo_to_exact(coeffs, denominator_power_two):
    """Z[omega]/(omega^4+1) coefficients divided by 2^exp to oracle ring."""
    if (
        len(coeffs) != 4
        or any(type(v) is not int for v in coeffs)
        or type(denominator_power_two) is not int
        or denominator_power_two < 0
    ):
        raise ValueError("cyclotomic encoding")
    a, b, c, d = coeffs
    return Exact((2 * a, b - d, 2 * c, b + d), denominator_power_two + 1)


def cyclo_sqrt_den_to_exact(coeffs, hadamards):
    """Z[omega] numerator divided by sqrt(2)^h to the oracle ring."""
    return cyclo_to_exact(coeffs, 0) * inv_sqrt_power(hadamards)


class LinearTailOracle:
    """Independent invertible CNOT/SWAP tail on an analytic/factorized state.

    The reversible linear transformation is represented by binary row masks.
    Its output can have physically connected entanglement even when the input
    is a product. Query costs polynomial for the admitted factorized input,
    not arbitrary post-tail nonlinear evolution.
    """

    def __init__(self, base, tail):
        self.base = base
        self.n = base.n
        self.tail = []
        rows = [1 << q for q in range(self.n)]
        for g in tail:
            op, w, _k = check_gate(self.n, g)
            if op in ("CX", "CNOT"):
                rows[w[1]] ^= rows[w[0]]
            elif op == "SWAP":
                rows[w[0]], rows[w[1]] = rows[w[1]], rows[w[0]]
            else:
                raise ValueError("tail must be linear reversible")
            self.tail.append([op, *w])
        self.rows = tuple(rows)

    def circuit(self):
        return self.base.circuit() + self.tail

    def inverse_basis(self, basis):
        if type(basis) is not int or not 0 <= basis < 1 << self.n:
            raise ValueError("basis")
        for op, a, b in reversed(self.tail):
            if op in ("CX", "CNOT"):
                if basis >> a & 1:
                    basis ^= 1 << b
            elif (basis >> a & 1) != (basis >> b & 1):
                basis ^= (1 << a) | (1 << b)
        return basis

    def amplitude(self, basis):
        return self.base.amplitude(self.inverse_basis(basis))

    def pauli(self, paulis):
        p = checked_paulis(self.n, paulis)
        x = sum(1 << q for q, s in p.items() if s in ("X", "Y"))
        z = sum(1 << q for q, s in p.items() if s in ("Y", "Z"))
        phase = sum(s == "Y" for s in p.values())
        xi = self.inverse_basis(x)
        zi = 0
        for q in range(self.n):
            if z >> q & 1:
                zi ^= self.rows[q]
        overlap = (xi & zi).bit_count()
        terms = []
        for q in range(self.n):
            a = xi >> q & 1
            b = zi >> q & 1
            if a or b:
                terms.append((q, "Y" if a and b else "X" if a else "Z"))
        return self.base.pauli(terms) * omega(2 * (phase - overlap))

    def marginal(self, wires):
        if (
            len(wires) > 12
            or len(set(wires)) != len(wires)
            or any(type(q) is not int or not 0 <= q < self.n for q in wires)
        ):
            raise ValueError("marginal")
        # Fourier inversion of diagonal Pauli moments.
        moments = [
            self.pauli([(q, "Z") for j, q in enumerate(wires) if k >> j & 1])
            for k in range(1 << len(wires))
        ]
        out = []
        for v in range(len(moments)):
            a = E0
            for k, m in enumerate(moments):
                a = a + m * omega(4 * ((k & v).bit_count() % 2))
            out.append(Exact(a.c, a.k + len(wires)))
        return out
