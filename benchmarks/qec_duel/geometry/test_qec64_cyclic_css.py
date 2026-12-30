"""Independent low-weight exact mass, CSS rank and compressed-state guard controls."""

import itertools
import json
import math
import unittest
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from qec64_cyclic_css import PZ, CyclicCodeSector, N, basis, code, orth, x_tail

D = Path(__file__).parent


class CyclicCSSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads((D / "qec64-cyclic-css.json").read_text())
        cls.sx = list(map(int, cls.r["x_stabilizers"]))
        cls.sz = list(map(int, cls.r["z_stabilizers"]))[:-1]
        cls.lx = int(cls.r["logical_x_witness"])
        cls.lz = int(cls.r["logical_z_witness"])

    def test_css_rank_and_logical(self):
        r = self.r
        self.assertEqual(
            (r["allocated_data_qubits"], r["active_data_qubits"], r["logical_qubits"]), (64, 63, 1)
        )
        self.assertEqual(len(basis(self.sx)), 19)
        self.assertEqual(len(basis(self.sz)), 43)
        self.assertTrue(all(not orth(x, z) for x in self.sx for z in self.sz))
        self.assertTrue(all(not orth(self.lx, z) for z in self.sz))
        self.assertTrue(all(not orth(self.lz, x) for x in self.sx))
        self.assertEqual(orth(self.lx, self.lz), 1)
        self.assertEqual(
            (r["certificate"]["distance_x_lower"], r["certificate"]["distance_z_lower"]), (15, 8)
        )
        _, _, _, _, _, cert = code(1, 14, 0, 7)
        self.assertEqual(cert, r["certificate"])

    def test_independent_integer_quotient_oracle(self):
        # Exhaustive separate dictionary oracle uses the actual selected logical-X
        # witness directly, without the 5-bit screen or NumPy histogram machinery.
        sig = [
            sum(((g >> q) & 1) << i for i, g in enumerate(self.sx)) | (((self.lx >> q) & 1) << 19)
            for q in range(N)
        ]
        mass = defaultdict(lambda: [0, 0])
        total = 0
        for w in range(5):
            weight = 9999 ** (4 - w)
            for pos in itertools.combinations(range(N), w):
                v = 0
                for q in pos:
                    v ^= sig[q]
                mass[v & ((1 << 19) - 1)][v >> 19] += weight
                total += 1
        self.assertEqual(total, sum(math.comb(N, w) for w in range(5)))
        low = sum(min(a, b) for a, b in mass.values()) * Fraction(9999 ** (N - 4), 10000**N)
        self.assertEqual(low, Fraction(self.r["exact_z_failure_lower"]))
        tail = 1 - sum(Fraction(math.comb(N, w)) * PZ**w * (1 - PZ) ** (N - w) for w in range(5))
        self.assertEqual(low + tail, Fraction(self.r["exact_z_failure_upper"]))
        xt = x_tail(Fraction(1, 1000), 15)
        self.assertEqual(xt, Fraction(self.r["exact_x_tail_upper"]))
        up = low + tail
        total_upper = up + xt - up * xt
        self.assertAlmostEqual(float(total_upper), self.r["total_failure_upper"], places=22)
        self.assertLess(float(total_upper), self.r["incumbent_failure"] / 2)

    def test_compact_frame_rejects_pending_and_preserves_logical(self):
        state = np.array([0.6, 0.8j])
        q = CyclicCodeSector(self.sx, self.sz, self.lx, self.lz, state)
        q.pauli(1 << 63, 0)
        self.assertNotEqual(q.syndrome(), (0, 0))
        with self.assertRaises(ValueError):
            q.logical(np.eye(2))
        q.pauli(1 << 63, 0)
        q.canonicalize()
        np.testing.assert_allclose(q.state, state)
        q.pauli(self.lx, self.lz)
        q.canonicalize()
        np.testing.assert_allclose(q.state, (state * np.array([1, -1]))[::-1])
        with self.assertRaises(ValueError):
            q.logical(np.zeros((2, 2)))

    def test_actual_virtual_receipt_and_scope(self):
        v = self.r["virtual"]
        self.assertEqual(v["exact_sparse_basis_branch_support"], 524288)
        self.assertEqual(v["probability_mass"], "1")
        self.assertTrue(v["logical_x_and_z_witnesses_verified"])
        self.assertTrue(v["combined_superposition_exceeds_existing_sparse_cap"])
        self.assertEqual(v["sampled_pauli_frame_cases"], 40)
        self.assertLess(v["max_compact_recovery_infidelity"], 1e-12)
        self.assertEqual(v["abstract_logical_steps"], 256)


if __name__ == "__main__":
    unittest.main()
