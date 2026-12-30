import unittest

from qec64_parity_next import JOINTDEN as JOINTDEN
from qec64_parity_next import D as D
from qec64_parity_next import Fraction as Fraction
from qec64_parity_next import coefficients as coefficients
from qec64_parity_next import compress as compress
from qec64_parity_next import compressed_score as compressed_score
from qec64_parity_next import exact_row as exact_row
from qec64_parity_next import extension as extension
from qec64_parity_next import independent_z as independent_z
from qec64_parity_next import itertools as itertools
from qec64_parity_next import json as json
from qec64_parity_next import orth as orth
from qec64_parity_next import score_extension as score_extension
from qec64_parity_next import screen_panel as screen_panel


class NextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
        cls.base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
        cls.r = json.loads((D / "qec64-parity-next.json").read_text())
        cls.c = tuple(list(map(int, cls.r[k])) for k in ("sx", "sz", "lx", "lz"))

    def test_exact_compression_and_oracle(self):
        p = screen_panel(self.base)
        f, g, _s = compress(p)
        self.assertEqual((f, len(g)), (274617, 66213))
        t = int(self.r["selected"]["mask"])
        self.assertEqual(t, 137441055771)
        self.assertEqual(compressed_score(t, f, g), score_extension(p, t))
        self.assertEqual(independent_z(self.c), 334540)
        self.assertEqual(extension(self.base, t), self.c)

    def test_weight_3_to_6_pair_coefficients(self):
        n = 12
        for d in range(6, 13):
            L = (1 << d) - 1
            for w in (3, 4, 5, 6):
                pairs = set()
                for pos in itertools.combinations(range(n), w):
                    a = sum(1 << i for i in pos)
                    b = a ^ L
                    if b.bit_count() <= w:
                        pairs.add(tuple(sorted((a, b))))
                self.assertEqual(len(pairs), coefficients(d, w, n))

    def test_exact_bound_and_direct_witness(self):
        q = self.r["selected"]
        v = exact_row(q["z_units"], int(q["mask"]), q["X_logical_weights_6_through_12"])
        self.assertEqual(Fraction(v[0], JOINTDEN), Fraction(q["exact_upper"]))
        self.assertLess(Fraction(q["exact_upper"]), Fraction(self.r["previous_exact_lower"]))
        d = self.r["independent_physical_X_enumeration"]
        self.assertEqual(d["weights_0_to_12"], [0] * 11 + [10, 73])
        w = int(d["minimum_witness"]["mask"])
        _sx, sz, _lx, lz = self.c
        self.assertEqual(w.bit_count(), 11)
        self.assertTrue(all(not orth(w, z) for z in sz))
        self.assertEqual(sum(orth(w, z) << i for i, z in enumerate(lz)), 291)

    def test_bounded_panel_and_negative_refinement(self):
        self.assertEqual(
            self.r["bounded_exact_Z_screen"],
            {"T7": 185737, "T8_initial": 184113, "T8_joint_new": 38387, "T8_total": 222500},
        )
        self.assertEqual(self.r["exact_X_counted_primary_finalists"], 121340)
        self.assertEqual(self.r["exact_X_counted_joint_finalists"], 988)
        self.assertLess(
            Fraction(self.r["best_primary"]["exact_upper"]),
            Fraction(self.r["best_joint_new"]["exact_upper"]),
        )


if __name__ == "__main__":
    unittest.main()
