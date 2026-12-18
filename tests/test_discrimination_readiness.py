"""Focused checks for the opt-in Gaussian-pair discrimination audit."""
import math
import unittest

from scripts.apedp_discrimination_readiness import (
    balanced_necessary,
    best_unit_budget,
    pair_diagnostic,
)


class TestDiscriminationReadiness(unittest.TestCase):
    def test_exact_covariance_cases(self):
        self.assertEqual(pair_diagnostic([1, 1], [1, 1], [1, 1], free_offset=True), (0, .5))
        self.assertAlmostEqual(pair_diagnostic([1, 1], [1, 1], [1, 1], offset_sd=1)[0], 2/3)
        self.assertEqual(pair_diagnostic([1, -1], [1, 1], [2, 2], offset_sd=2)[0], 4)
        self.assertEqual(pair_diagnostic([1, -1], [1, 1], [9, 9], rho=[1, 1]), pair_diagnostic([1, -1], [1, 1], [1, 1]))
        self.assertEqual(pair_diagnostic([2, 1], [1, 2], [3, 4])[0], 13)

    def test_budget_exhaustion_and_guards(self):
        for action, error in [
            (lambda: pair_diagnostic([1], [1], []), ValueError),
            (lambda: pair_diagnostic([1], [0], [1]), ValueError),
            (lambda: pair_diagnostic([1], [1], [True]), ValueError),
            (lambda: pair_diagnostic([1], [1], [1], rho=[1.1]), ValueError),
            (lambda: pair_diagnostic([1], [1], [1], free_offset=True, offset_sd=1), ValueError),
            (lambda: best_unit_budget([1]*6, [1]*6, 30, allocation_cap=10), OverflowError),
        ]:
            with self.assertRaises(error):
                action()
        self.assertEqual(best_unit_budget([2, 1], [1, 1], 5)[0], (4, 1))

    def test_public_pilot_witness(self):
        x = [77.6, 114.9, 141.1, 536.8, 593.1, 760.]
        a, k = 528.3166271610114, .00024963315615397666
        b, h = 284.6969436649114, .00046144123709195554
        d = [a*k*z/(1+k*z) + b*math.expm1(-h*z) for z in x]
        self.assertAlmostEqual(pair_diagnostic(d, [.10]*6, [1]*6)[1], .6479875454274)
        self.assertEqual(balanced_necessary(d, [.10]*6, .80), 5)
        self.assertEqual(balanced_necessary(d, [.10]*3+[.15]*3, .80), 8)
        kwargs = {"rho": [.2]*6, "offset_sd": .05}
        optimum = best_unit_budget(d, [.10]*3+[.15]*3, 12, **kwargs)
        self.assertEqual(optimum[3], 462)
        self.assertAlmostEqual(optimum[2], .6456317647041)
        self.assertIsNone(balanced_necessary(d, [.10]*3+[.15]*3, .80, **kwargs))


if __name__ == "__main__":
    unittest.main()
