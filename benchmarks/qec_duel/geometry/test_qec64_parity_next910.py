import unittest

from qec64_parity_next910 import D as D
from qec64_parity_next910 import Fraction as Fraction
from qec64_parity_next910 import bound as bound
from qec64_parity_next910 import coeff as coeff
from qec64_parity_next910 import compress as compress
from qec64_parity_next910 import compressed_score as compressed_score
from qec64_parity_next910 import extension as extension
from qec64_parity_next910 import independent_z as independent_z
from qec64_parity_next910 import itertools as itertools
from qec64_parity_next910 import json as json
from qec64_parity_next910 import orth as orth
from qec64_parity_next910 import score_extension as score_extension
from qec64_parity_next910 import screen_panel as screen_panel


class Next910Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
        cls.base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
        cls.r = json.loads((D / "qec64-parity-next910.json").read_text())
        cls.c = tuple(list(map(int, cls.r[k])) for k in ("sx", "sz", "lx", "lz"))

    def test_exact_oracle_and_subgroup(self):
        T = int(self.r["selected"]["mask"])
        self.assertEqual(T, 8865237303809)
        self.assertEqual(self.c, extension(self.base, T))
        self.assertEqual(independent_z(self.c), 330859)

    def test_general_weight7_pair_coefficients(self):
        n = 14
        for d in range(4, 15):
            L = (1 << d) - 1
            for w in range(2, 8):
                pairs = set()
                for pos in itertools.combinations(range(n), w):
                    a = sum(1 << j for j in pos)
                    b = a ^ L
                    if b.bit_count() <= w:
                        pairs.add(tuple(sorted((a, b))))
                self.assertEqual(len(pairs), coeff(d, w, n))

    def test_direct_witness_and_bound(self):
        r = self.r["selected"]
        c = [0] * 4 + r["X_logical_weights_4_through_14"]
        _lo, h, _x, f = bound(r["z_units"], c)
        self.assertEqual(f, [0, 0, 0, 0, 37422, 18542040])
        self.assertEqual(h, Fraction(r["exact_upper"]))
        self.assertLess(h, Fraction(self.r["previous_exact_lower"]))
        w = int(r["minimum_weight_witness"]["mask"])
        _sx, sz, _lx, lz = self.c
        self.assertEqual(w.bit_count(), 11)
        self.assertTrue(all(not orth(w, z) for z in sz))
        self.assertEqual(sum(orth(w, z) << i for i, z in enumerate(lz)), 183)

    def test_bounded_panel_and_compression(self):
        self.assertEqual(self.r["bounded_exact_Z_screen"], {"9": 297383, "10": 316286})
        self.assertEqual(self.r["X_partial_counted"], 2000)
        self.assertEqual(self.r["direct_finalists"], 48)
        self.assertTrue(self.r["strict_T10_over_T9"])
        p = screen_panel(self.base)
        f, g, _s = compress(p)
        self.assertEqual(compressed_score(8865237303809, f, g), score_extension(p, 8865237303809))


if __name__ == "__main__":
    unittest.main()
