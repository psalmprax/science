import unittest

from qec64_highrate import D as D
from qec64_highrate import Fraction as Fraction
from qec64_highrate import basis as basis
from qec64_highrate import exact_bounds as exact_bounds
from qec64_highrate import exact_z_units as exact_z_units
from qec64_highrate import independent_z as independent_z
from qec64_highrate import json as json
from qec64_highrate import make_family as make_family
from qec64_highrate import orth as orth
from qec64_highrate import pattern_panel as pattern_panel
from qec64_highrate import reference_15 as reference_15
from qec64_highrate import root_pairs as root_pairs
from qec64_highrate import steane_reference as steane_reference


class HighrateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads((D / "qec64-highrate.json").read_text())
        cls.q = cls.r["selected_k12"]
        cls.code = make_family(tuple(cls.q["root_parameters"]))

    def test_exact_family_panel(self):
        self.assertEqual(len(root_pairs()), 164)
        self.assertEqual(self.r["root_families_exactly_screened"], 164)
        self.assertEqual([len(x) for x in self.code], [18, 34, 12, 12])
        self.assertEqual(self.code[1][-1], 1 << 63)

    def test_logical_pairing_and_independent_rank(self):
        sx, sz, lx, lz = self.code
        self.assertEqual(len(basis(sx + lx)), 30)
        self.assertEqual(len(basis(sz + lz)), 46)
        self.assertTrue(all(not orth(x, z) for x in sx for z in sz + lz))
        self.assertTrue(all(not orth(x, z) for x in lx for z in sz))
        self.assertTrue(
            all(orth(x, z) == int(i == j) for i, x in enumerate(lx) for j, z in enumerate(lz))
        )

    def test_exact_full_logical_ml_oracle(self):
        self.assertEqual(independent_z(self.code), 435141)
        self.assertEqual(exact_z_units(self.code, pattern_panel())[0], 435141)
        self.assertEqual(
            exact_bounds(tuple(self.q["root_parameters"]), 435141)[1],
            Fraction(self.q["exact_upper"]),
        )

    def test_matched_reference_and_frontier(self):
        lo, _hi = reference_15()
        self.assertLess(Fraction(self.q["exact_upper"]), lo)
        self.assertLess(Fraction(self.r["selected_k9"]["exact_upper"]), steane_reference())
        for q in self.r["pareto_frontier"]:
            self.assertFalse(
                any(
                    z["logical_qubits"] >= q["logical_qubits"]
                    and Fraction(z["exact_upper"]) <= Fraction(q["exact_upper"])
                    and (
                        z["logical_qubits"] > q["logical_qubits"]
                        or Fraction(z["exact_upper"]) < Fraction(q["exact_upper"])
                    )
                    for z in self.r["all_candidates"]
                )
            )


if __name__ == "__main__":
    unittest.main()
