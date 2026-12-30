import random
import unittest

from qec64_shear_search import PX as PX
from qec64_shear_search import PZ as PZ
from qec64_shear_search import D as D
from qec64_shear_search import Fraction as Fraction
from qec64_shear_search import cols as cols
from qec64_shear_search import exact_bounds as exact_bounds
from qec64_shear_search import oracle as oracle
from qec64_shear_search import source as source
from qec64_shear_search import tail as tail
from qec64_shear_search import transform as transform
from qec64_shear_search import x_cx as x_cx
from qec64_shear_search import z_cx as z_cx


class ShearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior, cls.base = source(D / "qec64-cyclic-css.json")
        cls.seq = ((0, 3), (22, 20))
        cls.candidate = transform(cls.base, cls.seq)

    def test_symplectic_and_inverse(self):
        rng = random.Random(67)
        for _ in range(1000):
            x, z = rng.getrandbits(64), rng.getrandbits(64)
            a, b = x, z
            for c, t in self.seq:
                a = x_cx(a, c, t)
                b = z_cx(b, c, t)
            self.assertEqual((x & z).bit_count() % 2, (a & b).bit_count() % 2)
            self.assertLessEqual(abs(a.bit_count() - x.bit_count()), 2)
            for c, t in self.seq[::-1]:
                a = x_cx(a, c, t)
                b = z_cx(b, c, t)
            self.assertEqual((a, b), (x, z))
        self.assertEqual(transform(self.candidate, self.seq[::-1]), self.base)

    def test_column_update(self):
        b = cols(self.base)
        for c, t in self.seq:
            b[t] ^= b[c]
        self.assertEqual(b, cols(self.candidate))

    def test_independent_exact_oracle_and_bound(self):
        old, _ = oracle(self.base)
        new, _ = oracle(self.candidate)
        self.assertEqual(old, 101808)
        self.assertEqual(new, 89465)
        _lo, up, tx, tz, d = exact_bounds(new, 2)
        self.assertEqual(d, 13)
        self.assertLess(up, Fraction(self.prior["exact_z_failure_lower"]))
        self.assertEqual(tx, tail(PX, 6))
        self.assertEqual(tz, tail(PZ, 4))

    def test_css_rank_and_commutation(self):
        from axiom_gtc.css_code_sector import CSSCode

        c = CSSCode(64, *self.candidate)
        self.assertEqual(c.basis_support, 524288)
        self.assertEqual(c.sz[-1], 1 << 63)
        with self.assertRaises(ValueError):
            transform(self.base, [(0, 63)])


if __name__ == "__main__":
    unittest.main()
