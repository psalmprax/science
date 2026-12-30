"""Regression controls for exact ideal syndrome extraction and restricted fault audit."""

import json
import unittest
from pathlib import Path

from balanced_checks import degrees, extra_phases, support, verify_layers
from direct_fault_verify import verify as direct_verify
from grassl_verify import verify_structure
from signed_schedule import verify

D = Path(__file__).parent


class ScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = json.loads((D / "prior-parity-schedule.json").read_text())
        cls.new = json.loads((D / "parity-schedule.json").read_text())
        cls.p = json.loads((D / "fault-schedule-portfolio.json").read_text())
        cls.src = json.loads((D / "second-independent.json").read_text())

    def test_minimum_support_and_depth(self):
        n = self.new["basis"]
        self.assertEqual(verify_structure(n), verify_structure(self.src["selected"]["stabilizers"]))
        self.assertEqual([support(r).bit_count() for r in n], [7] * 12)
        self.assertEqual(int(max(degrees(n))), 6)
        self.assertEqual(len(self.p["new"]["selected"]["schedule"]), 7)
        self.assertEqual(len(self.p["prior"]["selected"]["schedule"]), 8)

    def test_signed_phase(self):
        rows = self.new["basis"]
        L = self.p["new"]["selected"]["schedule"]
        self.assertEqual(extra_phases(rows, L), [])
        self.assertEqual(verify(rows, L, [])["checked_signed_pauli_generators"], 54)
        with self.assertRaises(ValueError):
            verify(rows, L, [(0, 1)])

    def test_gate_faults_independent(self):
        new = direct_verify(self.new["basis"], self.p["new"]["selected"]["schedule"])
        old = direct_verify(self.old["basis"], self.p["prior"]["selected"]["schedule"])
        self.assertEqual((new["patterns"], new["fail_with_final"]), (1260, 0))
        self.assertEqual((old["patterns"], old["fail_with_final"]), (1440, 3))
        self.assertGreater(new["fail_observed_only"], 0)

    def test_duplicate_interaction_rejected(self):
        rows = self.new["basis"]
        L = [list(x) for x in self.p["new"]["selected"]["schedule"]]
        L[0].append(L[0][0])
        with self.assertRaises(AssertionError):
            verify_layers(rows, L)


if __name__ == "__main__":
    unittest.main()
