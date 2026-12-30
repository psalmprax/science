import numpy as np
import pytest

from apedp_dyn.omega_qdc_unitary import evolve, normalize, replay, target, verify


def problem(mode, n, **kw):
    return dict(schema="axiom.qdc.unitary/v1", mode=mode, qubits=n, **kw)


def vector(state, w):
    d, e = state
    v = np.zeros(1 << w, complex)
    omega = np.exp(1j * np.pi / 4)
    for i, a in d.items():
        v[i] = sum(x * omega**j for j, x in enumerate(a)) / 2**e
    return v


def test_exact_pauli_reference_against_independent_dense_matrices():
    n = 3
    rots = [("XYZ", 1), ("YZI", 5), ("III", 2), ("ZXZ", 7), ("IXY", 4)]
    P = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    U = np.eye(2**n, dtype=complex)
    identity = U.copy()
    for s, k in rots:
        A = np.array([[1.0]])
        for c in s[::-1]:
            A = np.kron(A, P[c])
        U = ((identity + A) + np.exp(1j * np.pi * k / 4) * (identity - A)) @ U / 2
    p = normalize(problem("pauli", n, rotations=rots))
    for i in range(2**n):
        np.testing.assert_allclose(vector(target(p, i), n), U[:, i], atol=1e-12)


def test_exact_qft_formula_all_columns():
    for n in (1, 2, 3):
        N = 1 << n
        p = normalize(problem("qft", n))
        for i in range(N):
            np.testing.assert_allclose(
                vector(target(p, i), n),
                np.exp(2j * np.pi * np.arange(N) * i / N) / np.sqrt(N),
                atol=1e-12,
            )


def test_phase_and_ancilla_mutations_rejected():
    p = problem("qft", 1)
    verify(p, 2, [("H", 0)])
    for g in [[("H", 0), ("G1",)], [("H", 0), ("CX", 0, 1)], [("H", 0), ("X", 1)], [("X", 0)]]:
        with pytest.raises(ValueError):
            verify(p, 2, g)
    with pytest.raises(ValueError):
        verify(problem("source", 1, width=2, gates=[("CX", 0, 1)]), 2, [("CX", 0, 1)])
    with pytest.raises(ValueError):
        verify(problem("pauli", 3, rotations=[]), 3, [("CX", 0, 2), ("CX", 0, 2)], topology="line")


def test_source_semantics_and_bounds():
    omega = np.exp(1j * np.pi / 4)
    np.testing.assert_allclose(
        vector(evolve(1, [("Y", 0), ("T", 0)], 0), 1), [0, 1j * omega], atol=1e-12
    )
    for p in [
        problem("qft", 4),
        problem("pauli", True, rotations=[]),
        problem("pauli", 2, rotations=[("ZZ", True)]),
        problem("source", 2, width=2, gates=[("CCX", 0, 1, 1)]),
    ]:
        with pytest.raises(ValueError):
            normalize(p)
    with pytest.raises(ValueError):
        replay({"schema": "axiom.qdc.unitary-receipt/v1", "status": "CERTIFIED"})


def test_exact_gate_engine_against_independent_dense_simulator():
    import random

    rng = random.Random(741029)
    w = 3
    N = 1 << w
    omega = np.exp(1j * np.pi / 4)
    one = {
        "H": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
        "S": np.diag([1, 1j]),
        "SDG": np.diag([1, -1j]),
        "T": np.diag([1, omega]),
        "TDG": np.diag([1, omega.conjugate()]),
    }
    for _ in range(10):
        U = np.eye(N, dtype=complex)
        g = []
        for _j in range(14):
            op = rng.choice([*one, "CX", "CZ", "SWAP", "CCX", "CCZ", "G3"])
            q = rng.sample(
                range(w),
                3
                if op in ("CCX", "CCZ")
                else 2
                if op in ("CX", "CZ", "SWAP")
                else 0
                if op == "G3"
                else 1,
            )
            g.append((op, *q))
            if op in one:
                A = np.array([[1.0]])
                for i in reversed(range(w)):
                    A = np.kron(A, one[op] if i == q[0] else np.eye(2))
            elif op == "G3":
                A = np.eye(N) * omega**3
            else:
                A = np.zeros((N, N), complex)
                for c in range(N):
                    bits = [(c >> i) & 1 for i in q]
                    r = c
                    v = 1
                    if op in ("CX", "CCX") and all(bits[:-1]):
                        r ^= 1 << q[-1]
                    elif op in ("CZ", "CCZ") and all(bits):
                        v = -1
                    elif op == "SWAP" and bits[0] != bits[1]:
                        r ^= (1 << q[0]) | (1 << q[1])
                    A[r, c] = v
            U = A @ U
        for i in range(N):
            np.testing.assert_allclose(vector(evolve(w, g, i), w), U[:, i], atol=1e-12)
