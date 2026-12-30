"""Independent actual mask and equation ledger consistency controls."""

import unittest
from fractions import Fraction

from verify_qec_equation_ledger import D, core, render


class EquationLedgerTests(unittest.TestCase):
    def test_exact_equations_and_ratio(self):
        d = core()
        self.assertEqual(d["bmask"], (255, 72340172838076673))
        self.assertEqual(d["umask"], (511, 18049651735527937))
        self.assertEqual(d["witness"], 8749316)
        self.assertEqual(d["c"]["logical_x_witness"], "3031245406183")
        self.assertEqual(d["c"]["logical_z_witness"], "2235716")
        self.assertGreater(d["baseline"] / d["up"], Fraction(28799, 1000))
        self.assertGreater(d["unequal"] / d["up"], Fraction(246875, 100000))

    def test_entire_displayed_numeric_register_and_source_hashes(self):
        text = (D / "QEC_EQUATION_COMPARISON_LEDGER.md").read_text()
        actual = text.split("<!-- BEGIN CHECKED REGISTER -->\n", 1)[1].split(
            "<!-- END CHECKED REGISTER -->", 1
        )[0]
        self.assertEqual(actual, render())


if __name__ == "__main__":
    unittest.main()
