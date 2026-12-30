import math
import random

import pytest

from apedp_dyn.omega_qdc_scalable import (
    ARITY,
    clifford_equal,
    clifford_zero_amplitude,
    inverse,
    mixed_equal,
    monomial_equal,
    monomial_signature,
    tableau,
    verify_segments,
)
from apedp_dyn.omega_qdc_unitary import equal, evolve, shift


def test_quadratic_path_sum_against_exact_small_unitaries():
    rng = random.Random(13712)
    for _ in range(120):
        n = 3
        g = []
        for _j in range(16):
            op = rng.choice(["H", "S", "SDG", "X", "Y", "Z", "CX", "CZ", "SWAP", "G3"])
            q = rng.sample(range(n), ARITY[op])
            g.append((op, *q))
        amp = clifford_zero_amplitude(n, g)
        d, e = evolve(n, g, 0)
        a = d.get(0, (0, 0, 0, 0))
        if amp is None:
            assert a == (0, 0, 0, 0)
        else:
            power, k = amp
            v = (
                sum(
                    x * complex(math.cos(i * math.pi / 4), math.sin(i * math.pi / 4))
                    for i, x in enumerate(a)
                )
                / 2**e
            )
            assert (
                abs(
                    v
                    - 2 ** (power / 2)
                    * complex(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4))
                )
                < 1e-10
            )
        clifford_equal(n, g + list(inverse(g)), [])
        with pytest.raises(ValueError):
            clifford_equal(n, g, [*g, ("G3",)])


def test_signed_tableau_against_exact_pauli_conjugation():
    rng = random.Random(8419)
    n = 3
    for _ in range(30):
        g = [
            (op, *rng.sample(range(n), ARITY[op]))
            for op in [
                rng.choice(["H", "S", "SDG", "X", "Y", "Z", "CX", "CZ", "SWAP"]) for j in range(12)
            ]
        ]
        for i, (x, z, s) in enumerate(tableau(n, g)):
            expected = []
            for k in range(n):
                a = (x >> k) & 1
                b = (z >> k) & 1
                if a or b:
                    expected.append(("IZXY"[2 * a + b], k))
            if s:
                expected.append(("G4",))
            actual = [*list(inverse(g)), ("X" if i < n else "Z", i % n), *g]
            for col in range(1 << n):
                assert equal(evolve(n, actual, col), evolve(n, expected, col))


def test_monomial_signature_matches_exact_small_and_global():
    rng = random.Random(1002)
    for _ in range(35):
        n = 4
        g = [
            (op, *rng.sample(range(n), ARITY[op]))
            for op in [
                rng.choice(["S", "SDG", "T", "TDG", "X", "Y", "Z", "CX", "CZ", "SWAP", "G1"])
                for j in range(30)
            ]
        ]
        rows, ph = monomial_signature(n, g)
        for c in range(1 << n):
            a = (c << 1) | 1
            out = sum(((r & a).bit_count() % 2) << i for i, r in enumerate(rows))
            e = sum(k for m, k in ph if a & m == m) % 8
            assert equal(evolve(n, g, c), ({out: shift((1, 0, 0, 0), e)}, 0))
        with pytest.raises(ValueError):
            monomial_equal(n, g, [*g, ("G1",)])


def test_scalable_and_segment_adversarial():
    n = 128
    g = [("H", i) for i in range(n)] + [("CX", i, i + 1) for i in range(n - 1)]
    assert clifford_equal(n, g + list(inverse(g)), [])["pauli_generators"] == 256
    with pytest.raises(ValueError):
        verify_segments(3, [("H", 0), ("T", 0)], [], [(1, 0)])
    with pytest.raises(ValueError):
        verify_segments(3, [("H", 0)], [], [(0, 0)])
    with pytest.raises(ValueError):
        monomial_signature(3, [("CX", True, 2)])
    assert verify_segments(3, [("H", 0), ("H", 0), ("T", 2)], [("T", 2)], [(2, 0), (3, 1)])[
        "status"
    ].startswith("EXACT")


def test_large_mixed_pullback_and_noncommuting_rejection():
    # Same T phase represented behind cancelling Hadamards and CNOT frames.
    n = 64
    a = [("CX", 0, 1), ("T", 1), ("CX", 0, 1), ("H", 3), ("T", 3), ("TDG", 3), ("H", 3)]
    b = [("CX", 0, 1), ("T", 1), ("CX", 0, 1)]
    assert mixed_equal(n, a, b)["method"].startswith("EXACT_MIXED")
    with pytest.raises(ValueError):
        mixed_equal(n, a, [*b, ("T", 0)])
    with pytest.raises(ValueError):
        mixed_equal(n, a, [*b, ("G1",)])
    rng = random.Random(274)
    for _ in range(20):
        g = [
            (op, *rng.sample(range(3), ARITY[op]))
            for op in [rng.choice(["H", "S", "T", "TDG", "CX", "X"]) for _ in range(15)]
        ]
        assert mixed_equal(3, g, g)
