"""Independent exact small-code and actual backend acceptance controls."""

import json
import unittest
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from qec64_rectangular import (
    ATOL,
    algebra_certificate,
    block_ranges,
    checks,
    exact_score,
    screen_score,
    search,
)

D = Path(__file__).parent


def brute_axis(lengths, p, axis):
    """Independent enumeration of all bitstrings, syndrome and logical-observable classes."""
    n = sum(lengths)
    zs, xs = checks(lengths)
    bs = block_ranges(lengths)
    # Choose one fixed logical witness of the complementary axis.
    witness = sum(1 << b[0] for b in bs) if axis == "X" else sum(1 << q for q in bs[0])
    rows = zs if axis == "X" else xs
    masses = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for e in range(1 << n):
        syn = tuple((e & r).bit_count() % 2 for r in rows)
        c = (e & witness).bit_count() % 2
        w = e.bit_count()
        masses[syn][c] += p**w * (1 - p) ** (n - w)
    return sum(min(v) for v in masses.values())


class QEC64Test(unittest.TestCase):
    def test_exact_scoring_matches_separate_coset_oracle(self):
        for lengths in [(2, 2), (2, 3, 3), (3, 3, 3), (2, 4, 3)]:
            p = Fraction(1, 11)
            q = Fraction(1, 17)
            fx = brute_axis(lengths, q, "Z")
            fz = brute_axis(lengths, p, "X")
            s = exact_score(lengths, p, q)
            got = Fraction(int(s["exact_numerator"]), int(s["exact_denominator"]))
            self.assertEqual(got, fx + fz - fx * fz)
            self.assertAlmostEqual(screen_score(lengths, float(p), float(q)), float(got), places=14)

    def test_search_and_geometry(self):
        s = search()
        best = s["selected"]
        base = s["baseline"]
        self.assertEqual(
            (s["partitions"], s["orientations_screened"], s["orientations_exactly_scored"]),
            (769, 1538, 1538),
        )
        self.assertEqual(
            s["exact_score_ranking_sha256"],
            json.loads((D / "qec64-rectangular.json").read_text())["exact_score_ranking_sha256"],
        )
        self.assertEqual(best["block_lengths"], [9, 9, 9, 9, 9, 9, 10])
        self.assertFalse(best["global_hadamard"])
        for arm in (best, base):
            self.assertEqual(sum(arm["block_lengths"]), 64)
            self.assertEqual(algebra_certificate(arm["block_lengths"])["stabilizer_rank"], 63)
        self.assertLess(best["any_logical_failure"], base["any_logical_failure"] / 10)

    def test_receipt_and_explicit_limitations(self):
        r = json.loads((D / "qec64-rectangular.json").read_text())
        self.assertTrue(all(x["syndromes_matched"] == 16 for x in r["virtual"].values()))
        self.assertTrue(
            all(x["max_recovery_infidelity_absolute"] < ATOL for x in r["virtual"].values())
        )
        self.assertTrue(all(x["discarded_norm_estimate"] < ATOL for x in r["virtual"].values()))
        self.assertTrue(all(x["max_bond"] <= 4 for x in r["virtual"].values()))
        self.assertTrue(
            all(
                max(
                    abs(a - b)
                    for a, b in zip(
                        x["logical_bloch_observed"], x["logical_bloch_expected"], strict=False
                    )
                )
                < ATOL
                for x in r["virtual"].values()
            )
        )
        self.assertEqual(r["orientations_exactly_scored"], 1538)
        self.assertLess(
            r["noise_panel"][0]["selected"]["any_logical_failure"],
            r["noise_panel"][0]["baseline"]["any_logical_failure"],
        )
        self.assertTrue(any(x["ratio_baseline_over_selected"] < 1 for x in r["noise_panel"]))


if __name__ == "__main__":
    unittest.main()
