import unittest

from qec64_parity_wide import D as D
from qec64_parity_wide import Fraction as Fraction
from qec64_parity_wide import compress as compress
from qec64_parity_wide import compressed_score as compressed_score
from qec64_parity_wide import extension as extension
from qec64_parity_wide import independent_z as independent_z
from qec64_parity_wide import itertools as itertools
from qec64_parity_wide import json as json
from qec64_parity_wide import math as math
from qec64_parity_wide import orth as orth
from qec64_parity_wide import score_extension as score_extension
from qec64_parity_wide import screen_panel as screen_panel
from qec64_parity_wide import xbound as xbound


class WideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
        cls.base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
        cls.r = json.loads((D / "qec64-parity-wide.json").read_text())
        cls.c = tuple(list(map(int, cls.r[k])) for k in ("sx", "sz", "lx", "lz"))

    def test_compressed_exact_panel(self):
        p = screen_panel(self.base)
        f, g, _s = compress(p)
        self.assertEqual((f, len(g)), (274617, 66213))
        for T in (1, 3, 5123, 787489, 528411):
            self.assertEqual(compressed_score(T, f, g), score_extension(p, T))

    def test_selected_oracle_and_subgroup(self):
        self.assertEqual(self.r["selected"]["mask"], "528411")
        self.assertEqual(extension(self.base, 528411), self.c)
        self.assertEqual(independent_z(self.c), 342387)
        self.assertLess(
            Fraction(self.r["selected"]["exact_upper"]), Fraction(self.r["previous_exact_lower"])
        )
        self.assertFalse(self.r["strict_T6_over_T5"])

    def test_general_pair_coefficients(self):
        # Independent reduced-universe brute event pair counting for each
        # logical distance; compare direct combinatorial formula.
        n = 12
        for d in range(8, 13):
            L = (1 << d) - 1
            for w in (4, 5, 6):
                pairs = set()
                for pos in itertools.combinations(range(n), w):
                    a = sum(1 << i for i in pos)
                    b = a ^ L
                    if b.bit_count() <= w:
                        pairs.add(tuple(sorted((a, b))))
                count = 0
                for j in range((d + 1) // 2, min(w, d) + 1):
                    if w - j > n - d:
                        continue
                    k = math.comb(d, j) * math.comb(n - d, w - j)
                    if 2 * j == d:
                        k //= 2
                    count += k
                self.assertEqual(len(pairs), count)
        x, f = xbound([0, 0, 0, 12, 69])
        self.assertEqual(f, [0, 0, 37422])
        self.assertAlmostEqual(float(x), 6.263038452699867e-13)

    def test_direct_witness(self):
        r = self.r["independent_physical_X_enumeration"]
        self.assertEqual(r["weights_0_to_12"], [0] * 11 + [12, 69])
        w = int(r["minimum_witness"]["mask"])
        _sx, sz, _lx, lz = self.c
        self.assertEqual(w.bit_count(), 11)
        self.assertTrue(all(not orth(w, z) for z in sz))
        self.assertEqual(sum(orth(w, z) << i for i, z in enumerate(lz)), 116)


if __name__ == "__main__":
    unittest.main()
