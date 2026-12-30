import unittest

from qec64_parity_optimized import PX as PX
from qec64_parity_optimized import ZTAIL as ZTAIL
from qec64_parity_optimized import D as D
from qec64_parity_optimized import Fraction as Fraction
from qec64_parity_optimized import extension as extension
from qec64_parity_optimized import independent_z as independent_z
from qec64_parity_optimized import json as json
from qec64_parity_optimized import math as math
from qec64_parity_optimized import orth as orth
from qec64_parity_optimized import reps as reps
from qec64_parity_optimized import verify_auto as verify_auto
from qec64_union_search import enumerate_unions


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
        cls.old = old
        cls.base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
        cls.r = json.loads((D / "qec64-parity-optimized.json").read_text())
        cls.code = tuple(list(map(int, cls.r[k])) for k in ("sx", "sz", "lx", "lz"))

    def test_exact_orbit_panel(self):
        rows, _co = enumerate_unions()
        self.assertEqual(len(rows), 784)
        self.assertEqual(sum(r[2] == 12 for r in rows), 246)
        verify_auto(self.base)
        self.assertEqual([len(reps(w)) for w in (1, 2, 3, 4)], [1, 7, 114, 1607])

    def test_exact_selected_z_oracle(self):
        self.assertEqual(self.r["selected_sites"], [0, 1, 10, 12])
        self.assertEqual(self.code, extension(self.base, 5123))
        # T is bits 0,1,10,12: 1+2+1024+4096=5123.
        self.assertEqual(independent_z(self.code), self.r["z_min_mass_units"])
        self.assertLess(Fraction(self.r["exact_upper"]), Fraction(self.old["exact_lower"]))

    def test_direct_witness_and_radius(self):
        w = self.r["independent_physical_X_enumeration"]
        self.assertEqual(w["weights_0_to_12"], [0] * 11 + [9, 58])
        a = int(w["minimum_witness"]["mask"])
        self.assertEqual(a.bit_count(), 11)
        _sx, sz, _lx, lz = self.code
        self.assertTrue(all(not orth(a, z) for z in sz))
        self.assertEqual(sum(orth(a, z) << i for i, z in enumerate(lz)), 178)
        sites = [q for q in range(64) if a >> q & 1]
        b = sum(1 << q for q in sites[:5])
        c = a ^ b
        self.assertEqual([orth(b, z) for z in sz], [orth(c, z) for z in sz])
        self.assertNotEqual([orth(b, z) for z in lz], [orth(c, z) for z in lz])

    def test_exact_x_tail_and_upper(self):
        p = PX
        n = 64
        x = 1 - sum(math.comb(n, w) * p**w * (1 - p) ** (n - w) for w in range(7))
        x += 67 * 462 * p**6 * (1 - p) ** 58
        z = Fraction(self.r["exact_lower"]) + ZTAIL
        self.assertEqual(z + x - z * x, Fraction(self.r["exact_upper"]))
        self.assertEqual(self.r["X_weight5_failure_count_upper"], 0)
        self.assertEqual(self.r["X_weight6_failure_count_upper"], 30954)


if __name__ == "__main__":
    unittest.main()
