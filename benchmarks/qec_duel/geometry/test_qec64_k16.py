import unittest

from qec64_k16_study import PAR as PAR
from qec64_k16_study import D as D
from qec64_k16_study import Fraction as Fraction
from qec64_k16_study import add_x_check as add_x_check
from qec64_k16_study import extension as extension
from qec64_k16_study import independent_z as independent_z
from qec64_k16_study import json as json
from qec64_k16_study import macwilliams as macwilliams
from qec64_k16_study import make_family as make_family
from qec64_k16_study import math as math
from qec64_k16_study import oracle64 as oracle64
from qec64_k16_study import orth as orth


class K16Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads((D / "qec64-k16-study.json").read_text())

    def test_exact_selector_and_subgroup(self):
        c = add_x_check(make_family(PAR), 51)
        self.assertEqual(independent_z(c), 297023)
        self.assertEqual(list(map(len, c)), [19, 29, 16, 16])
        for name in ("initial", "selected"):
            q = self.r[name]
            sx, sz, lx, lz = (list(map(int, q[k])) for k in ("sx", "sz", "lx", "lz"))
            self.assertEqual(len(sx) + len(sz), 48)
            self.assertEqual(len(lx), 16)
            self.assertTrue(all(not orth(x, z) for x in sx for z in sz + lz))
            self.assertTrue(all(not orth(x, z) for x in lx for z in sz))
            self.assertTrue(
                all(orth(x, z) == int(i == j) for i, x in enumerate(lx) for j, z in enumerate(lz))
            )

    def test_macwilliams_and_exact_ambiguity(self):
        q = self.r["initial"]
        B = q["X_dual_weight_histogram"]
        A = q["X_classical_weight_histogram"]
        self.assertEqual(macwilliams(B, 63), A)
        self.assertEqual(macwilliams(A, 63), B)
        g = {int(k): v for k, v in q["ambiguity_syndrome_group_histogram"].items()}
        self.assertEqual(sum((k - 1) * v for k, v in g.items()), 10553697)
        self.assertEqual(sum(math.comb(k, 2) * v for k, v in g.items()), 24570 * 462)

    def test_selected_oracle_and_lower_comparison(self):
        c = extension(add_x_check(make_family(PAR), 51), 9007199254740994)
        self.assertEqual(oracle64(c), 252778)
        q = self.r["selected"]
        self.assertEqual(
            macwilliams(q["X_dual_weight_histogram"], 64), q["X_classical_weight_histogram"]
        )
        for r in (q, self.r["initial"]):
            self.assertGreater(
                Fraction(r["exact_lower"]), Fraction(self.r["frozen_T12_exact_upper"])
            )

    def test_actual_virtual_receipt(self):
        for name in ("initial", "selected"):
            v = self.r[name]["virtual"]
            self.assertEqual(v["logical_coefficients"], 65536)
            self.assertEqual(v["recovery_cases"], 320)
            self.assertLess(v["max_infidelity"], 1e-12)
            self.assertEqual(v["amplitude_queries"], 512)


if __name__ == "__main__":
    unittest.main()
