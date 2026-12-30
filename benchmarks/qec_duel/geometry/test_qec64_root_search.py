"""Independent root search/count certificates, exact code distances and virtual receipt."""

import json
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from qec64_root_family_search import independent_bound, root_pairs
from qec64_root_tightening import sensitivity

D = Path(__file__).parent


class RootFamilyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.search = json.loads((D / "qec64-root-family-search.json").read_text())
        cls.tight = json.loads((D / "qec64-root-tightening.json").read_text())

    def test_exact_family_coverage_and_selected_code(self):
        pair, n = root_pairs()
        self.assertEqual(n, 16)
        self.assertEqual(len(pair), 8)
        self.assertEqual(self.search["quotient_selectors_evaluated"], 8384)
        self.assertEqual(self.search["selected_root_intervals"], [59, 13, 17, 6])
        self.assertEqual(self.search["selected_selector"], 1)
        self.assertTrue(self.search["strict_guaranteed_win"])
        self.assertEqual(self.search["failure_lower"], 0.0)
        xs = list(map(int, self.search["x_stabilizers"]))
        lx = int(self.search["logical_x_witness"])
        a, b = independent_bound(xs, lx)
        self.assertEqual(a, 0)
        self.assertEqual(str(b), self.search["independent_exact_z_upper"])

    def test_independent_cpp_low_weight_oracle(self):
        cxx = shutil.which("g++")
        if not cxx:
            self.skipTest("optional native verifier compiler")
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "verify"
            subprocess.run(
                [cxx, "-O3", "-std=c++17", str(D / "qec64_root_independent.cpp"), "-o", str(exe)],
                check=True,
            )
            a = self.search
            x = a["x_stabilizers"]
            z = a["z_stabilizers"]
            stdin = " ".join(
                map(str, [len(x), *x, len(z), *z, a["logical_x_witness"], a["logical_z_witness"]])
            )
            result = json.loads(subprocess.check_output([str(exe)], input=stdin, text=True))
            self.assertEqual(result, json.loads((D / "qec64-root-independent.json").read_text()))
            self.assertEqual(result["x_min_distance"], 14)
            self.assertEqual(result["z_witness_weight"], 9)
            self.assertEqual(
                result["x_weight7_failure_count"], self.tight["x"]["exact_weight7_failure_count"]
            )
            self.assertEqual(
                result["z_weight5_failure_count"], self.tight["z"]["weight5_failure_count"]
            )
            self.assertEqual(result["z_weight5_patterns"], self.tight["z"]["weight5_patterns"])
            witness = int(result["z_logical_witness"])
            self.assertTrue(all((witness & int(v)).bit_count() % 2 == 0 for v in x))
            self.assertEqual((witness & int(a["logical_x_witness"])).bit_count() % 2, 1)

    def test_rigor_and_sensitivity(self):
        r = self.tight
        self.assertEqual(r["x"]["exact_logical_X_distance"], 14)
        self.assertEqual(r["z"]["distance_Z_lower"], 9)
        upper = Fraction(r["total_failure_upper_exact"])
        lower = Fraction(r["total_failure_lower_exact"])
        self.assertLess(lower, upper)
        self.assertLess(float(upper), r["prior_lower"] / 700)
        refs = json.loads((D / "qec64-cyclic-css.json").read_text())
        self.assertEqual(
            sensitivity(
                r["x"]["exact_weight7_failure_count"], r["z"]["weight5_failure_count"], refs
            ),
            r["noise_panel"],
        )
        self.assertGreater(min(x["guaranteed_ratio"] for x in r["noise_panel"]), 90)

    def test_actual_virtual_scope(self):
        v = self.search["virtual"]
        self.assertEqual(v["correctable_state_cases"], 256)
        self.assertEqual(v["amplitude_queries_checked"], 512)
        self.assertLess(v["max_state_infidelity_abs"], 1e-12)
        self.assertIsNone(v["actual_sparse_basis_entries"])
        self.assertGreater(v["basis_support"], 1_000_000)


if __name__ == "__main__":
    unittest.main()
