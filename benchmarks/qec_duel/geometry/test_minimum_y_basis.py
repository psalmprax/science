"""Verify retained code space, elementary-resource accounting and optimizer replay."""

import json
import unittest
from pathlib import Path

from balanced_checks import degrees, support
from grassl_verify import verify_structure
from minimum_y_basis import optimize
from signed_schedule import verify

D = Path(__file__).parent


class MinimumYTest(unittest.TestCase):
    def test_candidate_basis_and_receipt(self):
        for file, cap in [("minimum-y-basis.json", 6), ("minimum-y-basis-degree7.json", 7)]:
            self.verify_receipt(file, cap)

    def verify_receipt(self, file, cap):
        results = json.loads((D / file).read_text())
        for name, f in [
            ("preceding", "parity-schedule.json"),
            ("higher_order", "higher-order-independent.json"),
        ]:
            old = json.loads((D / f).read_text())["basis"]
            new = results[name]["basis"]
            cert = results[name]["certificate"]
            self.assertEqual(verify_structure(new), verify_structure(old))
            self.assertEqual([support(x).bit_count() for x in new], [7] * 12)
            self.assertLessEqual(max(degrees(new)), cap)
            y = lambda rows: sum(((x & 32767) & (x >> 15)).bit_count() for x in rows)
            self.assertEqual(y(new), cert["after_y"])
            self.assertEqual(y(old), cert["before_y"])
            self.assertLess(y(new), y(old))
            for s in results[name]["portfolio"]["all"]:
                self.assertEqual(
                    verify(new, s["schedule"], [])["scheduled_elementary_gate_count"],
                    84 + 2 * y(new),
                )
            for x in results[name]["study"]["exact_finalists"]:
                self.assertEqual(x["locations_by_type"]["basis_change"], 4 * y(new))
                self.assertEqual(x["locations"], 273 + 4 * y(new))
            self.assertTrue(
                all(
                    x["all_masks_match"]
                    for x in results[name]["study"]["independent_forward"].values()
                )
            )

    def test_optimization_replay(self):
        for f in ("parity-schedule.json", "higher-order-independent.json"):
            rows = json.loads((D / f).read_text())["basis"]
            for cap in (6, 7):
                new, cert = optimize(rows, cap)
                self.assertEqual(cert["after_y"], cert["solver_lower_bound"])
                self.assertEqual(verify_structure(new), verify_structure(rows))


if __name__ == "__main__":
    unittest.main()
