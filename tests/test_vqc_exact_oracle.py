"""Small dense exact and analytic-large independent controls."""

import itertools
import unittest
from random import Random

import numpy as np

from apedp_dyn.vqc_exact_oracle import (
    E0,
    E1,
    EINV_SQRT2,
    DenseExact,
    DiagonalGraphOracle,
    Exact,
    GHZOracle,
    LinearTailOracle,
    ProductBlocksOracle,
    cyclo_sqrt_den_to_exact,
    cyclo_to_exact,
    inv_sqrt_power,
    omega,
)


class DenseTests(unittest.TestCase):
    def test_ring_and_exact_clifford_t(self):
        for k in range(8):
            self.assertEqual(omega(k) * omega(-k), E1)
        self.assertEqual(omega(1).complex().real, 2**-0.5)
        self.assertEqual(cyclo_to_exact([0, 1, 0, 0], 0), omega(1))
        self.assertEqual(cyclo_sqrt_den_to_exact([1, 0, 0, 0], 1), EINV_SQRT2)
        s = DenseExact(3).run([["H", 0], ["CX", 0, 1], ["CCX", 0, 1, 2], ["T", 2], ["TDG", 2]])
        self.assertEqual(s.amplitude(0), EINV_SQRT2)
        self.assertEqual(s.amplitude(7), EINV_SQRT2)
        self.assertEqual(s.norm(), E1)
        self.assertEqual(s.pauli([(0, "X"), (1, "X"), (2, "X")]), E1)
        self.assertEqual(s.marginal([2, 0]), [E1.half(), E0, E0, E1.half()])

    def test_random_dense_numeric_operator_reference(self):
        # Independent direct complex operator matrices via basis-index pairs;
        # no production GTC imports. Compare every amplitude in each panel.
        rng = Random(20261230)
        for n in (3, 4, 5):
            for _case in range(6):
                d = DenseExact(n)
                v = np.zeros(1 << n, complex)
                v[0] = 1
                for _ in range(25):
                    op = rng.choice(
                        (
                            "H",
                            "X",
                            "Y",
                            "S",
                            "SDG",
                            "T",
                            "TDG",
                            "Z",
                            "CX",
                            "CZ",
                            "CCX",
                            "CCZ",
                            "SWAP",
                        )
                    )
                    k = 3 if op in ("CCX", "CCZ") else 2 if op in ("CX", "CZ", "SWAP") else 1
                    w = rng.sample(range(n), k)
                    g = [op, *w]
                    d.apply(g)
                    out = np.zeros_like(v)
                    for i, a in enumerate(v):
                        b = i >> w[-1] & 1
                        if op == "H":
                            out[i] += a * ((-1) ** b) / np.sqrt(2)
                            out[i ^ (1 << w[-1])] += a / np.sqrt(2)
                        elif op == "Y":
                            out[i ^ (1 << w[-1])] += a * (1j if not b else -1j)
                        elif op in ("X", "CX", "CCX"):
                            out[i ^ (1 << w[-1]) if all(i >> q & 1 for q in w[:-1]) else i] += a
                        elif op == "SWAP":
                            out[i ^ ((1 << w[0]) | (1 << w[1])) if (i >> w[0] & 1) != b else i] += a
                        else:
                            phase = {"Z": 4, "S": 2, "SDG": 6, "T": 1, "TDG": 7, "CZ": 4, "CCZ": 4}[
                                op
                            ]
                            out[i] += (
                                a * np.exp(1j * np.pi * phase / 4)
                                if all(i >> q & 1 for q in w)
                                else a
                            )
                    v = out
                self.assertEqual(d.norm(), E1)
                np.testing.assert_allclose([a.complex() for a in d.v], v, rtol=0, atol=5e-14)

    def test_invalid_and_negative_controls(self):
        for g in (["CCX", 0, 0, 1], ["H", 3], ["P8", 0, 0.5], ["RZ", 0, 1], ["H"]):
            with self.assertRaises(ValueError):
                DenseExact(3).apply(g)
        with self.assertRaises(ValueError):
            DenseExact(15)
        s = DenseExact(2).run([["H", 0], ["CX", 0, 1], ["T", 1]])
        wrong = DenseExact(2).run([["H", 0], ["CX", 0, 1]])
        self.assertNotEqual(s.amplitude(3), wrong.amplitude(3))
        self.assertNotEqual(s.pauli([(0, "X"), (1, "X")]), wrong.pauli([(0, "X"), (1, "X")]))
        with self.assertRaises(ValueError):
            s.pauli([(0, "X"), (0, "Z")])


class StructuredTests(unittest.TestCase):
    def compare_all(self, o, n):
        s = DenseExact(n).run(o.circuit())
        self.assertEqual(s.norm(), E1)
        for i in range(1 << n):
            self.assertEqual(o.amplitude(i), s.amplitude(i))
        for mask in itertools.product(("I", "X", "Y", "Z"), repeat=n):
            p = list(enumerate(mask))
            self.assertEqual(o.pauli(p), s.pauli(p), p)
        self.assertEqual(o.marginal([n - 1, 0]), s.marginal([n - 1, 0]))

    def test_ghz_every_pauli(self):
        for k in range(8):
            self.compare_all(GHZOracle(3, k), 3)

    def test_graph_every_pauli_mixed_phases(self):
        self.compare_all(DiagonalGraphOracle(4, [(0, 1), (1, 3), (0, 2), (2, 3)], [1, 2, 3, 7]), 4)

    def test_block_factorization(self):
        b = ProductBlocksOracle(
            [
                (2, [["H", 0], ["CX", 0, 1], ["T", 1], ["H", 1]]),
                (2, [["H", 0], ["H", 1], ["CZ", 0, 1], ["T", 0]]),
            ]
        )
        self.compare_all(b, 4)

    def test_connected_linear_tail_exact(self):
        base = ProductBlocksOracle([(1, [["H", 0], ["T", 0], ["H", 0]])] * 4)
        o = LinearTailOracle(base, [["CX", 0, 1], ["CX", 1, 2], ["SWAP", 2, 3], ["CX", 3, 0]])
        self.compare_all(o, 4)
        n = 128
        large = LinearTailOracle(
            ProductBlocksOracle([(1, [["H", 0], ["T", 0], ["H", 0]])] * n),
            [["CX", q, q + 1] for q in range(n - 1)],
        )
        self.assertEqual(large.inverse_basis((1 << n) - 1), 1)
        self.assertEqual(
            large.marginal([0, 1]), [large.base.marginal([0, 1])[i] for i in [0, 3, 2, 1]]
        )

    def test_large_analytic_identities(self):
        n = 128
        s = GHZOracle(n, 1)
        self.assertEqual(s.amplitude(0), EINV_SQRT2)
        self.assertEqual(s.amplitude((1 << n) - 1), omega(1) * EINV_SQRT2)
        self.assertEqual(s.pauli([(q, "X") for q in range(n)]), Exact((0, 1, 0, 0), 1))
        g = DiagonalGraphOracle(n, [(q, q + 1) for q in range(n - 1)], [1] * n)
        self.assertEqual(g.amplitude(0), inv_sqrt_power(n))
        self.assertEqual(g.marginal([0, 3, n - 1]), [Exact((1, 0, 0, 0), 3)] * 8)
        self.assertEqual(g.pauli([(0, "Z"), (n - 1, "Z")]), E0)
        self.assertEqual(g.pauli([(4, "X"), (3, "Z"), (5, "Z")]), Exact((0, 1, 0, 0), 1))
        self.assertEqual(g.pauli([(4, "Y"), (3, "Z"), (5, "Z")]), Exact((0, 1, 0, 0), 1))
        wrong = DiagonalGraphOracle(n, [(q, q + 1) for q in range(n - 1) if q != 3], [1] * n)
        self.assertNotEqual(
            g.pauli([(4, "X"), (3, "Z"), (5, "Z")]), wrong.pauli([(4, "X"), (3, "Z"), (5, "Z")])
        )


if __name__ == "__main__":
    unittest.main()
