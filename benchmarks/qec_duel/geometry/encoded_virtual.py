"""Bounded virtual quantum computer using the latest actual [[15,3,5]] code.
Physical statevector, abstract encoded logical gates and ideal syndrome extraction.
No native logical hardware gadget, noisy threshold, or quantum advantage claim.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

# Single-threaded BLAS is faster for these small repeated vector operations.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

D = Path(__file__).parent
N = 15
K = 3
MASK = (1 << N) - 1
DIM = 1 << N
IDX = np.arange(DIM, dtype="uint32")
SEED = 261226
HEAD = "85c45e558f1794976ee7bfd411798ca3eb901863"


def anti(a, b):
    return (((a & MASK) & (b >> N)).bit_count() + ((a >> N) & (b & MASK)).bit_count()) & 1


def rank(rows):
    basis = {}
    for r in rows:
        while r:
            h = r.bit_length() - 1
            if h in basis:
                r ^= basis[h]
            else:
                basis[h] = r
                break
    return len(basis)


def subgroup(rows):
    out = {0}
    for r in rows:
        out |= {r ^ s for s in out}
    return out


def nullspace(constraints, width):
    a = [int(r) for r in constraints]
    piv = []
    j = 0
    for col in range(width):
        i = next((i for i in range(j, len(a)) if (a[i] >> col) & 1), None)
        if i is None:
            continue
        a[i], a[j] = a[j], a[i]
        for i in range(len(a)):
            if i != j and (a[i] >> col) & 1:
                a[i] ^= a[j]
        piv.append(col)
        j += 1
    out = []
    for free in set(range(width)) - set(piv):
        v = 1 << free
        for row, col in zip(a, piv, strict=False):
            if (row >> free) & 1:
                v ^= 1 << col
        assert all((v & r).bit_count() % 2 == 0 for r in constraints)
        out.append(v)
    return out


def logical_pairs(rows):
    if (
        len(rows) != N - K
        or rank(rows) != len(rows)
        or any(anti(a, b) for a, b in product(rows, repeat=2))
    ):
        raise ValueError("not the required commuting rank-12 stabilizer code")
    c = nullspace([(g >> N) | ((g & MASK) << N) for g in rows], 2 * N)
    base = list(rows)
    q = []
    for v in c:
        if rank([*base, v]) > len(base):
            q.append(v)
            base.append(v)
    if len(q) != 2 * K:
        raise ValueError("logical quotient dimension")
    xs = []
    zs = []
    while q:
        a = q.pop(0)
        j = next((i for i, b in enumerate(q) if anti(a, b)), None)
        if j is None:
            raise ValueError("degenerate quotient")
        b = q.pop(j)
        xs.append(a)
        zs.append(b)
        q = [v ^ (a if anti(v, b) else 0) ^ (b if anti(v, a) else 0) for v in q]
    assert all(not anti(v, g) for v, g in product(xs + zs, rows))
    assert all(anti(xs[i], zs[j]) == (i == j) for i, j in product(range(K), repeat=2))
    assert not any(anti(a, b) for a, b in product(xs, xs)) and not any(
        anti(a, b) for a, b in product(zs, zs)
    )
    assert rank([*rows, *xs, *zs]) == N + K
    return xs, zs


def signed(e):
    x, z = e & MASK, e >> N
    return x, z, (x & z).bit_count() % 4


def pauli_mul(a, b):
    x, z, p = a
    u, v, q = b
    return x ^ u, z ^ v, (p + q + 2 * ((z & u).bit_count() & 1)) % 4


def signed_subgroup(rows):
    out = {0: (0, 0, 0)}
    for r in rows:
        p = signed(r)
        new = {k ^ r: pauli_mul(p, v) for k, v in out.items()}
        if out.keys() & new.keys():
            raise ValueError("dependent signed checks")
        out.update(new)
    return out


@lru_cache(maxsize=32)
def action(e):
    x, z, p = signed(e)
    perm = IDX ^ np.uint32(x)
    phase = (1j**p) * (1 - 2 * (np.bitwise_count(perm & np.uint32(z)) % 2).astype(np.int8))
    return perm, phase


def pauli(e, v):
    perm, phase = action(e)
    return phase * v[perm]


def project(e, v, sign=1):
    return (v + sign * pauli(e, v)) * 0.5


def dot(a, b):
    return np.vdot(a, b)


def norm(v):
    return float(np.linalg.norm(v))


def fidelity(a, b):
    return float(np.clip(abs(dot(a, b)) ** 2 / (dot(a, a).real * dot(b, b).real), 0, 1))


def make_basis(rows, xs, zs):
    rng = np.random.default_rng(SEED)
    v = rng.normal(size=DIM) + 1j * rng.normal(size=DIM)
    for g in [*rows, *zs]:
        v = project(g, v)
    if norm(v) < 1e-14:
        raise ValueError("vanishing code projection")
    zero = v / norm(v)
    basis = []
    for i in range(1 << K):
        a = zero.copy()
        for q, x in enumerate(xs):
            if i >> q & 1:
                a = pauli(x, a)
        basis.append(a)
    return np.column_stack(basis)


class EncodedMachine:
    def __init__(self, rows):
        self.rows = tuple(rows)
        self.xs, self.zs = logical_pairs(rows)
        self.basis = make_basis(rows, self.xs, self.zs)

    def zero(self):
        return self.basis[:, 0].copy()

    def encode(self, v):
        return self.basis @ v

    def decode(self, v):
        return self.basis.conj().T @ v

    def gate(self, v, name, q, t=None):
        x, z = self.xs[q], self.zs[q]
        if name == "H":
            return (pauli(x, v) + pauli(z, v)) / math.sqrt(2)
        if name == "X":
            return pauli(x, v)
        if name == "Z":
            return pauli(z, v)
        if name in ("S", "T"):
            a = project(z, v)
            b = v - a
            return a + (1j if name == "S" else np.exp(1j * np.pi / 4)) * b
        if name == "CX":
            if t == q or t is None:
                raise ValueError("CX distinct qubits")
            a = project(z, v)
            return a + pauli(self.xs[t], v - a)
        raise ValueError(name)

    def basis_projector(self, v, i):
        for q, z in enumerate(self.zs):
            v = project(z, v, 1 - 2 * ((i >> q) & 1))
        return v

    def probabilities(self, v):
        return np.array([norm(self.basis_projector(v, i)) ** 2 for i in range(1 << K)])

    def controlled_phase(self, v, a, b, angle):
        if a == b:
            raise ValueError("distinct controlled-phase qubits")
        both = project(self.zs[a], project(self.zs[b], v, -1), -1)
        return v + (np.exp(1j * angle) - 1) * both

    def qft(self, v):
        for j in reversed(range(K)):
            v = self.gate(v, "H", j)
            for k in reversed(range(j)):
                v = self.controlled_phase(v, k, j, np.pi / (1 << (j - k)))
        for i in range(K // 2):
            j = K - 1 - i
            for a, b in ((i, j), (j, i), (i, j)):
                v = self.gate(v, "CX", a, b)
        return v


# Independent small dense logical reference acts by explicit amplitude pairs.
SINGLE = {
    "H": np.array([[1, 1], [1, -1]]) / math.sqrt(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Z": np.diag([1, -1]),
    "S": np.diag([1, 1j]),
    "T": np.diag([1, np.exp(1j * np.pi / 4)]),
}


def ref_gate(v, name, q, t=None):
    out = np.zeros_like(v, dtype="complex128")
    if name == "CX":
        for i, a in enumerate(v):
            out[i ^ ((1 << t) if (i >> q) & 1 else 0)] = a
    else:
        for i, a in enumerate(v):
            s = (i >> q) & 1
            for u in (0, 1):
                out[(i & ~(1 << q)) | (u << q)] += SINGLE[name][u, s] * a
    return out


def all_errors(maxweight=2):
    for w in range(maxweight + 1):
        for pos in combinations(range(N), w):
            for ls in product((1, 2, 3), repeat=w):
                yield sum(
                    ((a & 1) << q) | ((a >> 1) << (q + N)) for q, a in zip(pos, ls, strict=False)
                )


def syndrome(e, rows):
    return sum(anti(e, g) << i for i, g in enumerate(rows))


def correction_table(rows):
    span = subgroup(rows)
    table = {}
    degenerate = 0
    checked = 0
    for e in all_errors(2):
        s = syndrome(e, rows)
        checked += 1
        if s in table:
            if e ^ table[s] not in span:
                raise ValueError("uncorrectable error ambiguity")
            degenerate += 1
        else:
            table[s] = e
    return table, checked, degenerate


def measure_checks(v, rows, rng):
    s = 0
    probs = []
    for i, g in enumerate(rows):
        plus = project(g, v)
        p = float(np.clip(norm(plus) ** 2, 0, 1))
        minus = v - plus
        bit = int(rng.random() >= p)
        out = minus if bit else plus
        prob = norm(out) ** 2
        if prob <= 1e-24:
            raise ArithmeticError("zero-probability outcome sampled")
        v = out / math.sqrt(prob)
        s |= bit << i
        probs.append(prob)
    return v, s, probs


def schedule_branches(rows, layers):
    # Full 27-qubit circuit has twelve ancillas. For each computational ancilla
    # assignment the schedule is a signed data-only Pauli product, so verify
    # all 4096 branches exactly, without allocating a dense 2^27 statevector.
    expected = {(i, q) for i, r in enumerate(rows) for q in range(N) if ((r | (r >> N)) >> q) & 1}
    actual = []
    for layer in layers:
        if len({i for i, q in layer}) != len(layer) or len({q for i, q in layer}) != len(layer):
            raise ValueError("layer collision")
        actual.extend(tuple(x) for x in layer)
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("missing or duplicate check interaction")
    operations = []
    for i, q in actual:
        r = rows[i]
        e = (r & (1 << q)) | (r & (1 << (N + q)))
        operations.append((i, signed(e)))
    for b in range(1 << len(rows)):
        a = (0, 0, 0)
        want = (0, 0, 0)
        for i, p in operations:
            if b >> i & 1:
                a = pauli_mul(p, a)
        for i, r in enumerate(rows):
            if b >> i & 1:
                want = pauli_mul(signed(r), want)
        if a != want:
            raise ValueError(f"controlled branch phase mismatch {b}")
    return 1 << len(rows)


def ancilla_readout(eigenvalues):
    # Factorized state exact for joint data eigenstate: |ψ> ⊗ sum_b product_i lambda_i^b_i |b>/sqrt(2^m)
    m = len(eigenvalues)
    a = np.array([1.0], dtype=complex)
    for value in eigenvalues:
        a = np.kron(np.array([1, value]) / math.sqrt(2), a)
    for i in range(m):
        t = a.reshape(-1, 2, 1 << i).copy()
        a = np.stack(
            ((t[:, 0] + t[:, 1]) / math.sqrt(2), (t[:, 0] - t[:, 1]) / math.sqrt(2)), axis=1
        ).reshape(-1)
    return abs(a) ** 2


def run():
    t0 = time.monotonic()
    raw = json.loads((D / "higher-order-independent.json").read_text())
    source = tuple(raw["selected"]["stabilizers"])
    schedule = json.loads((D / "minimum-y-basis-degree7.json").read_text())["higher_order"]
    rows = tuple(schedule["basis"])
    if subgroup(rows) != subgroup(source):
        raise ValueError("schedule not selected code")
    selected = {r["seed"]: r["schedule"] for r in schedule["portfolio"]["all"]}
    machine = EncodedMachine(rows)
    basis = machine.basis
    eye = np.eye(1 << K, dtype=complex)
    gram = float(np.max(abs(basis.conj().T @ basis - eye)))
    eigen = 0.0
    logical_error = 0.0
    for j in range(1 << K):
        v = basis[:, j]
        for row in rows:
            eigen = max(eigen, norm(pauli(row, v) - v))
        for q in range(K):
            logical_error = max(
                logical_error,
                norm(pauli(machine.xs[q], v) - basis[:, j ^ (1 << q)]),
                norm(pauli(machine.zs[q], v) - (1 - 2 * ((j >> q) & 1)) * v),
            )
    assert max(gram, eigen, logical_error) < 1e-10
    signedspan = signed_subgroup(rows)
    signs = []
    for r in source:
        a = signedspan[r]
        p = (a[2] - signed(r)[2]) % 4
        assert p % 2 == 0
        signs.append(1 if p == 0 else -1)
    circuits = {
        "bell": [("H", 0, None), ("CX", 0, 1)],
        "ghz": [("H", 0, None), ("CX", 0, 1), ("CX", 1, 2)],
        "phase_interference": [("H", 0, None), ("S", 0, None), ("S", 0, None), ("H", 0, None)],
        "nonclifford": [
            ("H", 0, None),
            ("T", 0, None),
            ("CX", 0, 2),
            ("S", 1, None),
            ("H", 2, None),
            ("T", 2, None),
            ("CX", 2, 1),
        ],
    }
    rng = np.random.default_rng(SEED + 1)
    for j in range(16):
        gates = []
        for _ in range(24):
            name = ["H", "S", "T", "CX"][int(rng.integers(4))]
            q = int(rng.integers(K))
            t = (q + int(rng.integers(1, K))) % K if name == "CX" else None
            gates.append((name, q, t))
        circuits[f"random_{j}"] = gates
    maxerr = 0.0
    maxleak = 0.0
    steps = 0
    special = {}
    test_state = None
    for name, gates in circuits.items():
        v = machine.zero()
        r = eye[:, 0].copy()
        for gate in gates:
            v = machine.gate(v, *gate)
            r = ref_gate(r, *gate)
            decoded = machine.decode(v)
            maxerr = max(maxerr, float(np.max(abs(decoded - r))))
            maxleak = max(maxleak, max(0.0, 1 - float(np.vdot(decoded, decoded).real)))
            steps += 1
        p = machine.probabilities(v)
        assert np.max(abs(p - abs(r) ** 2)) < 1e-10
        if name in ("bell", "ghz", "phase_interference", "nonclifford"):
            special[name] = {
                "probabilities": p.tolist(),
                "max_amplitude_difference": float(np.max(abs(machine.decode(v) - r))),
            }
        if name == "nonclifford":
            test_state = v.copy()
    assert np.allclose(special["bell"]["probabilities"], [0.5, 0, 0, 0.5, 0, 0, 0, 0], atol=1e-10)
    assert np.allclose(special["ghz"]["probabilities"], [0.5, 0, 0, 0, 0, 0, 0, 0.5], atol=1e-10)
    assert special["phase_interference"]["probabilities"][1] > 1 - 1e-10
    # Independent reference inversion about mean for three logical qubits.
    v = machine.zero()
    r = np.ones(1 << K, dtype=complex) / math.sqrt(1 << K)
    for q in range(K):
        v = machine.gate(v, "H", q)
    target = 5
    for _ in range(2):
        v = v - 2 * machine.basis_projector(v, target)
        r[target] *= -1
        r = 2 * r.mean() - r
        for q in range(K):
            v = machine.gate(v, "H", q)
        v = 2 * machine.basis_projector(v, 0) - v
        for q in range(K):
            v = machine.gate(v, "H", q)
    gp = machine.probabilities(v)
    gerr = float(np.max(abs(machine.decode(v) - r)))
    assert abs(gp[target] - 121 / 128) < 1e-10 and gerr < 1e-10
    assert maxerr < 1e-10 and maxleak < 1e-10
    qft_matrix = np.exp(
        2j * np.pi * np.outer(np.arange(1 << K), np.arange(1 << K)) / (1 << K)
    ) / math.sqrt(1 << K)
    qft_error = 0.0
    qft_states = 0
    for logical in [*eye.T, machine.decode(test_state)]:
        physical = machine.qft(machine.encode(logical))
        qft_error = max(
            qft_error, float(np.max(abs(machine.decode(physical) - qft_matrix @ logical)))
        )
        qft_states += 1
    assert qft_error < 1e-10
    branches = {str(seed): schedule_branches(rows, selected[seed]) for seed in (261226, 261234)}
    table, count, degenerate = correction_table(rows)
    assert count == 991
    chosen = list(all_errors(2))
    max_recovery_error = 0.0
    max_recovery_vector_error = 0.0
    min_prob = 1.0
    min_fidelity = 1.0
    ancilla_error = 0.0
    syndrome_exact = 0
    min_eigen = 1.0
    for e in chosen:
        corrupted = pauli(e, test_state)
        measured, s, prob = measure_checks(corrupted, rows, rng)
        want = syndrome(e, rows)
        assert s == want
        syndrome_exact += 1
        corrected = pauli(table[s], measured)
        f = fidelity(corrected, test_state)
        min_fidelity = min(min_fidelity, f)
        max_recovery_error = max(max_recovery_error, abs(1 - f))
        min_prob = min(min_prob, min(prob))
        ov = dot(test_state, corrected)
        aligned = corrected * ov.conjugate() / abs(ov)
        max_recovery_vector_error = max(
            max_recovery_vector_error, norm(aligned - test_state / norm(test_state))
        )
        # Readout amplitudes resulting from verified full interleaved schedule branches.
        eig = [float(dot(corrupted, pauli(g, corrupted)).real) for g in rows]
        min_eigen = min(min_eigen, min(abs(x) for x in eig))
        ap = ancilla_readout(np.sign(eig))
        ancilla_error = max(ancilla_error, float(abs(ap[s] - 1)), float(abs(np.sum(ap) - 1)))
        assert ap[s] > 1 - 1e-10
    assert max(max_recovery_error, max_recovery_vector_error) < 1e-10
    # Coherent two-syndrome superposition: measure actual amplitudes, then correct.
    e1 = 1
    e2 = 1 << N
    coherent = (pauli(e1, test_state) + pauli(e2, test_state)) / math.sqrt(2)
    assert abs(norm(coherent) - 1) < 1e-10
    p1 = coherent.copy()
    for i, g in enumerate(rows):
        p1 = project(g, p1, 1 - 2 * ((syndrome(e1, rows) >> i) & 1))
    p2 = coherent.copy()
    for i, g in enumerate(rows):
        p2 = project(g, p2, 1 - 2 * ((syndrome(e2, rows) >> i) & 1))
    assert abs(norm(p1) ** 2 - 0.5) < 1e-10 and abs(norm(p2) ** 2 - 0.5) < 1e-10
    assert (
        fidelity(pauli(table[syndrome(e1, rows)], p1), test_state) > 1 - 1e-10
        and fidelity(pauli(table[syndrome(e2, rows)], p2), test_state) > 1 - 1e-10
    )
    wrong = pauli(table[syndrome(e2, rows)], pauli(e1, test_state))
    wrong_leak = float(norm(machine.decode(wrong)) ** 2)
    assert wrong_leak < 1e-10
    # Undetectable logical Pauli cannot be recovered by syndrome alone.
    invisible = pauli(machine.xs[0], machine.zero())
    invis_s = syndrome(machine.xs[0], rows)
    assert invis_s == 0 and fidelity(invisible, machine.zero()) < 1e-10
    bad = [list(layer) for layer in selected[261226]]
    bad[0] = bad[0] + bad[0][:1]
    try:
        schedule_branches(rows, bad)
        raise AssertionError("duplicate interaction accepted")
    except ValueError:
        pass
    return {
        "source_head": HEAD,
        "source_receipt_sha256": {
            name: hashlib.sha256((D / name).read_bytes()).hexdigest()
            for name in ("higher-order-independent.json", "minimum-y-basis-degree7.json")
        },
        "source_selected_stabilizers": source,
        "extraction_basis": rows,
        "source_generator_eigenvalue_signs": signs,
        "logical_x_masks": machine.xs,
        "logical_z_masks": machine.zs,
        "physical_data_qubits": N,
        "logical_qubits": K,
        "physical_complex_amplitudes": DIM,
        "physical_state_bytes_complex128": int(machine.zero().nbytes),
        "logical_basis_matrix_bytes": int(basis.nbytes),
        "logical_reference_amplitudes": 1 << K,
        "logical_state_bytes_complex128": (1 << K) * 16,
        "logical_state_only_compression_ratio": DIM // (1 << K),
        "basis_gram_max_error": gram,
        "stabilizer_eigenvector_norm_error": eigen,
        "logical_pauli_action_norm_error": logical_error,
        "circuits": len(circuits),
        "logical_gate_steps_compared": steps,
        "max_logical_amplitude_difference": maxerr,
        "max_codespace_leakage": maxleak,
        "examples": special,
        "grover": {
            "target": target,
            "iterations": 2,
            "success_probability": float(gp[target]),
            "expected": 121 / 128,
            "max_amplitude_difference": gerr,
        },
        "qft": {"states_compared": qft_states, "max_amplitude_difference": qft_error},
        "ideal_schedule_branch_checks": branches,
        "ideal_syndrome_extraction_state_samples": len(chosen),
        "all_correctable_pauli_weight_le_2": count,
        "unique_syndromes": len(table),
        "degenerate_errors": degenerate,
        "matched_syndrome_samples": syndrome_exact,
        "min_recovery_fidelity": min_fidelity,
        "min_measurement_branch_probability": min_prob,
        "maximum_recovery_infidelity_clipped": max_recovery_error,
        "maximum_recovery_phase_aligned_vector_norm_error": max_recovery_vector_error,
        "minimum_absolute_check_eigenvalue_expectation": min_eigen,
        "max_factorized_ancilla_readout_error": ancilla_error,
        "coherent_error_branch_probabilities": [norm(p1) ** 2, norm(p2) ** 2],
        "negative_control_wrong_recovery_code_probability": wrong_leak,
        "negative_control_undetectable_logical_syndrome": invis_s,
        "negative_control_duplicate_schedule_rejected": True,
        "elapsed_seconds": time.monotonic() - t0,
        "scope": "Classical 15-data-qubit amplitude simulation and 3 abstract encoded logical qubits; actual selected ideal syndrome schedule checked exactly branchwise and factorized ancilla readout; no noisy physical syndrome, native logical-gadget fault tolerance, hardware speedup or quantum advantage.",
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=D / "encoded-virtual.json")
    a = p.parse_args()
    r = run()
    a.out.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2))
