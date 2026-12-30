"""Minimum-weight and actual combined CNOT schedule proof controls."""

import hashlib
import json
import unittest
from pathlib import Path

from cyclic_extraction_basis import optimize, rank

D = Path(__file__).parent


class CyclicBasisTest(unittest.TestCase):
    def test_exact_basis_replay_and_resource_bounds(self):
        for balanced, name in [
            (True, "cyclic-extraction-basis.json"),
            (False, "cyclic-extraction-basis-greedy.json"),
        ]:
            pinned = json.loads((D / name).read_text())
            generated = optimize(balanced)
            # JSON integer keys of weight histogram are strings on disk.
            self.assertEqual(json.loads(json.dumps(generated)), pinned)
            x = list(map(int, pinned["x_checks"]))
            z = list(map(int, pinned["z_checks"]))
            self.assertEqual((rank(x), rank(z)), (19, 44))
            self.assertEqual(sum(m.bit_count() for m in x + z), 630)
            self.assertEqual(pinned["x_certificate"]["full_span_count"], 524288)
            self.assertEqual(pinned["z_certificate"]["weight8_span_rank"], 43)
            self.assertTrue(pinned["z_certificate"]["minimum_total_support_certified"])
            if balanced:
                self.assertEqual((pinned["max_data_degree_x"], pinned["max_data_degree_z"]), (6, 6))

    def test_final_noisy_receipt_uses_exact_published_schedules(self):
        r = json.loads((D / "qec64-noisy-extraction-final.json").read_text())
        digest = lambda f: hashlib.sha256((D / f).read_bytes()).hexdigest()
        self.assertEqual(r["source_sha256"], digest("qec64-cyclic-css.json"))
        self.assertEqual(
            r["basis_source_sha256"]["cyclic_min_support_greedy"],
            digest("cyclic-extraction-basis-greedy.json"),
        )
        self.assertEqual(
            r["basis_source_sha256"]["cyclic_min_support_balanced"],
            digest("cyclic-extraction-basis.json"),
        )
        self.assertEqual(r["combined_schedule_sha256"], digest("cyclic-interleave-schedule.json"))
        self.assertEqual(
            r["incumbent_combined_schedule_sha256"], digest("incumbent-interleave-schedule.json")
        )

    def test_schedule_and_mutation(self):
        # Independent check code does not invoke CP-SAT, but the optional dependency
        # is needed to import the research scheduler entry point.
        try:
            from cyclic_interleave_schedule import schedule_checks
        except ImportError:
            self.skipTest("optional OR-Tools")
        r = json.loads((D / "cyclic-interleave-schedule.json").read_text())
        x = list(map(int, r["source_balanced_basis"]["x_checks"]))
        z = list(map(int, r["source_balanced_basis"]["z_checks"]))
        for a in r["arms"]:
            if "layers" in a:
                self.assertEqual(schedule_checks(x, z, a["layers"]), a["proof"])
        a = next(a for a in r["arms"] if a["depth"] == 15)
        self.assertEqual(a["proof"]["cnot_layers"], 15)
        self.assertEqual(max(v.bit_count() for v in x + z), 15)
        bad = [list(L) for L in a["layers"]]
        bad[0] = bad[0] + bad[0][:1]
        with self.assertRaises(ValueError):
            schedule_checks(x, z, bad)
        old = json.loads((D / "incumbent-interleave-schedule.json").read_text())
        xx = list(map(int, old["source_incumbent_basis"]["x_checks"]))
        zz = list(map(int, old["source_incumbent_basis"]["z_checks"]))
        a = old["arms"][0]
        self.assertEqual(schedule_checks(xx, zz, a["layers"]), a["proof"])
        self.assertEqual(a["proof"]["cnot_layers"], 19)


if __name__ == "__main__":
    unittest.main()
