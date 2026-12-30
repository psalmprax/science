"""Regression controls for exact temporal schedule comparison."""

import itertools
import json
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from elementary_temporal import combine, elementary_locations, encode_round, verify_forward
from repeated_fault_audit import aggregate_keys, channel_bound, first_round_locations, round_events

D = Path(__file__).parent


class ElementaryTemporalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = json.loads((D / "higher-order-independent.json").read_text())
        cls.rows = x["basis"]
        cls.port = x["fault_portfolio"]
        cls.base = cls.port["selected"]["schedule"]

    def test_elementary_forward_and_ideal_model_projection(self):
        for L in [self.base, self.port["all"][0]["schedule"]]:
            self.assertTrue(verify_forward(self.rows, L)["all_masks_match"])
            a = elementary_locations(self.rows, L)
            actual = Counter(
                ("controlled_gate" if kind == "two_qubit_gate" else kind, tuple(sorted(v)))
                for kind, v in a
                if kind != "basis_change"
            )
            old = Counter((k, tuple(sorted(v))) for k, v in first_round_locations(self.rows, L))
            self.assertEqual(actual, old)
            self.assertEqual(sum(name == "basis_change" for name, _ in a), 70)

    def test_original_two_round_events_replayed(self):
        loc = first_round_locations(self.rows, self.base)
        new, types = combine(encode_round(self.rows, loc, 0), encode_round(self.rows, loc, 1))
        old, prior = round_events(self.rows, self.base)
        np.testing.assert_array_equal(new, old)
        self.assertEqual(types, prior)

    def test_pairs_by_independent_fraction_oracle(self):
        # Three toy locations with deliberate syndrome collisions and a 15-way weight convention.
        events = np.array(
            [[0, 1 | (1 << 36), 15], [1, 1 | (2 << 36), 15], [2, 2 | (4 << 36), 15]],
            dtype=np.uint64,
        )
        p = Fraction(1, 100)
        L = 3
        keys, h, counts = aggregate_keys(events)
        self.assertEqual(counts, 3)
        mass = Counter()
        for r in range(3):
            for subset in itertools.combinations([int(k) for _, k, _ in events], r):
                val = 0
                for k in subset:
                    val ^= k
                mass[val] += p**r * (1 - p) ** (L - r)
        observed = Counter()
        for k, m in mass.items():
            observed[k & ((1 << 24) - 1)] = max(observed[k & ((1 << 24) - 1)], m)
        observed[0] = mass[0]
        fail = sum(mass.values()) - sum(observed.values())
        r = channel_bound(keys, h, L, p, False)
        self.assertAlmostEqual(r["failure_lower"], float(fail), places=15)
        self.assertAlmostEqual(r["omitted_ge3_fault_mass"], float(p**3), places=15)

    def test_receipt_structure_and_equal_resources(self):
        result = json.loads((D / "elementary-temporal.json").read_text())
        for code in result.values():
            self.assertEqual(code["pairs_screened"], code["schedule_count"] ** 2)
            baseline = code["baseline"]
            for v in code["exact_finalists"]:
                self.assertEqual(v["locations_by_type"], baseline["locations_by_type"])
                self.assertEqual(v["two_event_patterns"], baseline["two_event_patterns"])
            self.assertLessEqual(
                code["best_observed"]["bounds"][2]["failure_upper"],
                baseline["bounds"][2]["failure_upper"],
            )
            self.assertLessEqual(
                code["best_terminal"]["bounds"][3]["failure_upper"],
                baseline["bounds"][3]["failure_upper"],
            )
            self.assertTrue(all(v["all_masks_match"] for v in code["independent_forward"].values()))


if __name__ == "__main__":
    unittest.main()
