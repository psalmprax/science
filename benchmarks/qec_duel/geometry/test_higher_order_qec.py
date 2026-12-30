import json
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from balanced_checks import extra_phases, support
from direct_fault_verify import verify as direct_verify
from grassl_verify import exact_tail, verify_structure
from repeated_fault_audit import aggregate_keys, channel_bound
from repeated_forward_verify import check
from signed_schedule import verify

D = Path(__file__).parent


class HigherOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = json.loads((D / "higher-order-independent.json").read_text())
        cls.old = json.loads((D / "second-independent.json").read_text())
        cls.r = json.loads((D / "repeated-fault-audit.json").read_text())

    def test_exact_capacity_and_distance(self):
        p, q = Fraction(1, 1000), Fraction(1, 10000)
        probs = ((1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q)
        a = exact_tail(probs, self.old["selected"]["stabilizers"])
        b = exact_tail(probs, self.x["selected"]["stabilizers"])
        self.assertEqual(b["distance"], 5)
        self.assertLess(b["failure_upper"], a["failure_lower"] * 0.92)

    def test_ideal_schedule_and_independent_faults(self):
        rows = self.x["basis"]
        L = self.x["fault_portfolio"]["selected"]["schedule"]
        self.assertEqual(
            verify_structure(rows), verify_structure(self.x["selected"]["stabilizers"])
        )
        self.assertEqual(sum(support(r).bit_count() for r in rows), 84)
        self.assertEqual(len(L), 7)
        self.assertEqual(extra_phases(rows, L), [])
        self.assertEqual(verify(rows, L, [])["checked_signed_pauli_generators"], 54)
        self.assertEqual(direct_verify(rows, L)["fail_with_final"], 0)
        self.assertEqual(check(rows, L)["single_pauli_patterns"], 1416)

    def test_small_exact_pair_tail(self):
        # Three binary fault locations, each has one deterministic Pauli event,
        # use 15 units of probability weight per event.
        events = np.array(
            [[0, 1 | (1 << 36), 15], [1, 1 | (2 << 36), 15], [2, 2 | (4 << 36), 15]],
            dtype=np.uint64,
        )
        k, h, pairs = aggregate_keys(events)
        self.assertEqual(pairs, 3)
        self.assertEqual(int(h[2].sum()), 225 * 3)
        p = Fraction(1, 100)
        r = channel_bound(k, h, 3, p, False)
        self.assertEqual(r["omitted_ge3_fault_mass"], float(p**3))
        self.assertGreaterEqual(r["failure_upper"], r["failure_lower"])

    def test_repeated_audit_qualification(self):
        a = self.r["new"]
        b = self.r["higher_order"]
        self.assertEqual(a["locations"], b["locations"])
        self.assertEqual(b["distinct_location_two_event_patterns"], 3864408)
        self.assertEqual(b["single_perfect_terminal"]["weighted_failures"], 0)
        self.assertLess(b["bounds"][0]["failure_upper"], a["bounds"][0]["failure_lower"])
        self.assertGreater(b["bounds"][1]["failure_lower"], a["bounds"][1]["failure_lower"])


if __name__ == "__main__":
    unittest.main()
