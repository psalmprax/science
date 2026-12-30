import json
import unittest
from fractions import Fraction

from qec64_k16_refine import D as D
from qec64_k16_refine import as_json as as_json
from qec64_k16_refine import macwilliams as macwilliams
from qec64_k16_refine import selected_code as selected_code


class TestT4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads((D / "qec64-k16-refine.json").read_text())

    def test_code(self):
        self.assertEqual(as_json(selected_code()), {k: self.r[k] for k in ("sx", "sz", "lx", "lz")})
        self.assertEqual(self.r["attachment_sites"], [3, 8, 20, 32])

    def test_direct_histogram(self):
        r = self.r
        self.assertEqual(
            macwilliams(r["X_dual_weight_histogram"], 64), r["X_classical_weight_histogram"]
        )
        self.assertEqual(
            [
                x - s
                for x, s in zip(
                    r["X_classical_weight_histogram"],
                    r["X_stabilizer_weight_histogram"],
                    strict=False,
                )
            ][:15],
            r["X_logical_weights_0_through_14"],
        )
        self.assertEqual(
            min(i for i, v in enumerate(r["active_X_stabilizer_weight_histogram"]) if i and v), 16
        )

    def test_bounds(self):
        r = self.r
        self.assertEqual(r["z_units"], 227384)
        self.assertEqual(r["X_distance"], 9)
        self.assertLess(Fraction(r["exact_lower"]), Fraction(r["frozen_T12_exact_upper"]))
        self.assertGreater(Fraction(r["exact_upper"]), Fraction(r["frozen_T12_exact_lower"]))
        self.assertFalse(r["strictly_better_than_T2"])
        self.assertFalse(r["strictly_better_than_T12"])

    def test_virtual(self):
        v = self.r["virtual"]
        self.assertEqual(v["recovery_cases"], 320)
        self.assertEqual(v["amplitude_queries"], 512)
        self.assertLess(v["max_infidelity"], 1e-12)
        self.assertTrue(v["undetectable_logical_control"])


if __name__ == "__main__":
    unittest.main()
