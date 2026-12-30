import unittest
from fractions import Fraction

from qec_study import best_five, candidate_failure, exact_axis_hist, exact_failure, geometry_spaces


class QECGeometryTest(unittest.TestCase):
    def test_exact_repetition_arithmetic(self):
        hist, d = exact_axis_hist(3, (), (3, 6))
        p = Fraction(1, 100)
        self.assertEqual(d, 3)
        self.assertEqual(exact_failure(hist, 3, p), 3 * p * p * (1 - p) + p**3)

    def test_noncommuting_and_rank(self):
        with self.assertRaises(ValueError):
            exact_axis_hist(3, (1,), (1,))
        with self.assertRaises(ValueError):
            exact_axis_hist(3, (1, 1), ())

    def test_nested_known_family(self):
        spaces = dict(geometry_spaces())
        hx, hz = spaces[(1,)], spaces[(1, 3)]
        p, q = Fraction(1, 1000), Fraction(1, 10000)
        f, dx, dz, _fx, _fz = candidate_failure(hx, hz, p, q)
        self.assertEqual((dx, dz), (5, 3))
        self.assertEqual(len(hx) + len(hz), 12)
        self.assertAlmostEqual(float(f), 1.3665639963832911e-6, places=18)
        self.assertEqual(candidate_failure(hx, hz, Fraction(0), Fraction(0))[0], 0)
        b = best_five(p, q)
        self.assertEqual(b["tested_orientations"], 7776)
        self.assertGreater(b["best_total"] / float(f), 16)
        reverse = candidate_failure(hx, hz, q, p)[0]
        self.assertGreater(float(reverse), b["best_total"])

    def test_published_comparator_and_tail(self):
        from grassl_verify import SELECTED, exact_tail

        p, q = Fraction(1, 1000), Fraction(1, 10000)
        probs = ((1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q)
        base = exact_tail(probs)
        selected = exact_tail(probs, SELECTED)
        self.assertEqual((base["distance"], selected["distance"]), (5, 5))
        self.assertEqual(sum(selected["verified_counts_by_weight"][i] for i in range(5)), 123841)
        self.assertGreater(base["failure_lower"] / selected["failure_upper"], 2)


if __name__ == "__main__":
    unittest.main()
