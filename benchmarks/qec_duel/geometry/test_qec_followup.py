"""Independent checks of distance-preserving neighborhood and selected code."""

import json
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from clifford_neighborhood import E, inspect
from clifford_neighborhood import trans as cxcz
from grassl_verify import SELECTED, anti, exact_tail, verify_structure
from orient_search import orient
from pauli_geometry import trans as pauli

D = Path(__file__).parent


class TestFollowup(unittest.TestCase):
    def test_baseline_vectorized_distance_screen(self):
        self.assertEqual(len(E), 123841)
        self.assertIsNotNone(inspect(E))
        self.assertLess(inspect(E), 5e-8)

    def test_symplectic_pauli_transvection(self):
        p = np.uint32(133124)
        rng = np.random.default_rng(128)
        for a, b in rng.integers(0, 1 << 30, size=(100, 2), dtype=np.uint32):
            x = int(pauli(a, p))
            y = int(pauli(b, p))
            self.assertEqual(int(pauli(np.uint32(x), p)), int(a))
            self.assertEqual(anti(x, y), anti(int(a), int(b)))

    def test_provenance_distance_and_failure(self):
        n = json.loads((D / "neighbor-orients.json").read_text())["selected"]
        s = json.loads((D / "second-orients.json").read_text())["selected"]
        v = json.loads((D / "second-independent.json").read_text())
        g = [int(cxcz(cxcz(r, "CX", 11, 2), "CZ", 8, 13)) for r in SELECTED]
        self.assertEqual(orient(g, np.asarray(n["orientation"])), n["stabilizers"])
        h = [
            int(pauli(pauli(np.uint32(r), np.uint32(133124)), np.uint32(276824064)))
            for r in n["stabilizers"]
        ]
        self.assertEqual(orient(h, np.asarray(s["orientation"])), s["stabilizers"])
        px, pz = Fraction(1, 1000), Fraction(1, 10000)
        p = ((1 - px) * (1 - pz), px * (1 - pz), (1 - px) * pz, px * pz)
        old = exact_tail(p, SELECTED)
        new = exact_tail(p, s["stabilizers"])
        self.assertEqual(new["distance"], 5)
        self.assertLess(new["failure_upper"], old["failure_lower"])
        self.assertEqual(new["upper_exact"], v["independent"][0]["new"]["upper_exact"])
        weights = [((r & 32767) | (r >> 15)).bit_count() for r in v["minimum_support_basis"]]
        self.assertEqual(weights, [7] * 12)
        self.assertEqual(
            verify_structure(v["minimum_support_basis"]), verify_structure(s["stabilizers"])
        )


if __name__ == "__main__":
    unittest.main()
