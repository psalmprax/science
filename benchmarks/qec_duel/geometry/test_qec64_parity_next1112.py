import unittest

from qec64_parity_next1112 import PX as PX
from qec64_parity_next1112 import TAIL8 as TAIL8
from qec64_parity_next1112 import ZTAIL as ZTAIL
from qec64_parity_next1112 import D as D
from qec64_parity_next1112 import Fraction as Fraction
from qec64_parity_next1112 import coeff as coeff
from qec64_parity_next1112 import compress as compress
from qec64_parity_next1112 import compressed_score as compressed_score
from qec64_parity_next1112 import extension as extension
from qec64_parity_next1112 import independent_z as independent_z
from qec64_parity_next1112 import itertools as itertools
from qec64_parity_next1112 import json as json
from qec64_parity_next1112 import orth as orth
from qec64_parity_next1112 import score_extension as score_extension
from qec64_parity_next1112 import screen_panel as screen_panel


class Next1112Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
        cls.base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
        cls.r = json.loads((D / "qec64-parity-next1112.json").read_text())
        cls.c = tuple(list(map(int, cls.r[k])) for k in ("sx", "sz", "lx", "lz"))

    def test_exact_oracle_and_subgroup(self):
        T = int(self.r["selected"]["mask"])
        self.assertEqual(T, 619317511169)
        self.assertEqual(self.c, extension(self.base, T))
        self.assertEqual(independent_z(self.c), 329133)

    def test_general_weight7_pair_coefficients(self):
        n = 14
        for d in range(2, 15):
            L = (1 << d) - 1
            for w in range(1, 8):
                pairs = set()
                for pos in itertools.combinations(range(n), w):
                    a = sum(1 << j for j in pos)
                    b = a ^ L
                    if b.bit_count() <= w:
                        pairs.add(tuple(sorted((a, b))))
                self.assertEqual(len(pairs), coeff(d, w, n))

    def test_direct_witness_and_bound(self):
        r = self.r["selected"]
        c = [0] * 2 + r["X_logical_weights_2_through_14"]
        f = [sum(c[d] * coeff(d, w) for d in range(2, 2 * w + 1)) for w in range(1, 8)]
        self.assertEqual(f, [0, 0, 0, 0, 0, 43428, 18787428])
        x = TAIL8 + sum(n * PX**w * (1 - PX) ** (64 - w) for w, n in enumerate(f, 1))
        lo = Fraction(r["exact_lower"])
        z = lo + ZTAIL
        self.assertEqual(z + x - z * x, Fraction(r["exact_upper"]))
        self.assertLess(Fraction(r["exact_upper"]), Fraction(self.r["previous_exact_lower"]))
        w = int(r["minimum_weight_witness"]["mask"])
        _sx, sz, _lx, lz = self.c
        self.assertEqual(w.bit_count(), 11)
        self.assertTrue(all(not orth(w, z) for z in sz))
        self.assertEqual(sum(orth(w, z) << i for i, z in enumerate(lz)), 202)

    def test_bounded_panel_and_compression(self):
        self.assertEqual(self.r["bounded_exact_Z_screen"], {"11": 334985, "12": 342075})
        self.assertEqual(self.r["partial_X_counted"], 3906)
        self.assertEqual(self.r["partial_X_survivors"], 29)
        self.assertEqual(self.r["direct_finalists"], 29)
        p = screen_panel(self.base)
        f, g, _s = compress(p)
        self.assertEqual(compressed_score(619317511169, f, g), score_extension(p, 619317511169))


if __name__ == "__main__":
    unittest.main()
