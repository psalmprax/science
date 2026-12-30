"""Exact recovery synthesis and independent fault-mass controls."""

import json
import random
import unittest
from fractions import Fraction
from pathlib import Path

from qec64_noise_stress import source_arms
from qec64_noisy_extraction import commutation
from qec64_recovery_lift import PauliLift, risk

D = Path(__file__).parent


class RecoveryLiftTests(unittest.TestCase):
    def test_exact_coset_right_inverse_and_single_double_minimum(self):
        for _name, code, _ticks in source_arms():
            lift = PauliLift(code)
            self.assertEqual(len(lift.elim), 65)
            for i in range(65):
                u, v = lift.lift(1 << i)
                self.assertEqual(commutation(u, v, *code), 1 << i)
            rng = random.Random(606)
            for _ in range(30):
                q, r = rng.sample(range(64), 2)
                x = 1 << q
                z = 1 << r
                label = commutation(x, z, *code)
                u, v = lift.lift(label)
                self.assertEqual(commutation(u, v, *code), label)
                self.assertLessEqual((u | v).bit_count(), 2)
            self.assertEqual(lift.lift(0), (0, 0))
            with self.assertRaises(ValueError):
                lift.lift(1 << 65)

    def test_conditional_recovery_fault_oracle(self):
        # Toy L=1 extraction event, 15 equiprobable outcomes represented by the
        # unit-denominator convention. One gate correction, 6 bad no-fault
        # cases and 9 good; single XYZ recovery fault can rescue exactly one
        # outcome from each of three groups of 2 (6 good joint cases out of 45).
        p = Fraction(1, 10)
        pr = Fraction(1, 20)
        L = 1
        hist = {1: [15, 6, 39]}
        r = risk(hist, L, p, pr)
        independent = p * Fraction(6, 15) * (1 - pr) + p * pr * Fraction(39, 45)
        self.assertAlmostEqual(r["failure_lower"], float(independent), places=15)
        self.assertEqual(r["omitted_mass"], 0.0)

    def test_receipt_recovery_weighted_mass_and_prior_identity(self):
        d = json.loads((D / "qec64-recovery-lift.json").read_text())["arms"]
        old = json.loads((D / "qec64-noisy-extraction-final.json").read_text())
        for name, v in d.items():
            hist = {int(k): x for k, x in v["histogram_units_total_fail0_fail1"].items()}
            a = next(r for r in old["results"] if r["rounds"] == 3 and r["name"] == name)
            self.assertEqual(sum(t[0] for t in hist.values()), 15 * v["locations"])
            self.assertEqual(
                sum(t[1] for t in hist.values()),
                a["observed_only"]["failure_intervals"][0]["single_fault_failure_units"],
            )
            p = Fraction(1, 10_000_000)
            r = risk(hist, v["locations"], p, Fraction(0))
            self.assertEqual(
                r["failure_lower"], a["observed_only"]["failure_intervals"][0]["failure_lower"]
            )
            self.assertEqual(
                r["failure_upper"], a["observed_only"]["failure_intervals"][0]["failure_upper"]
            )
        for i in range(4):
            self.assertLess(
                d["cyclic_combined"]["bounds"][i]["failure_upper"],
                min(
                    d[n]["bounds"][i]["failure_lower"]
                    for n in ("incumbent", "incumbent_interleaved", "incumbent_combined")
                ),
            )


if __name__ == "__main__":
    unittest.main()
