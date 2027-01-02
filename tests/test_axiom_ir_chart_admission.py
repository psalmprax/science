import unittest

from apedp_dyn.axiom_ir_chart_admission import (
    cardinality_bound,
    chart,
    hmr_drop_counterexample,
    inverse,
    verify_fixed_chart_context,
    verify_gauge_free_panel,
)


class ChartTests(unittest.TestCase):
    def test_exact_12bit_cardinality(self):
        r = cardinality_bound()
        self.assertEqual(
            (r["domain_size"], r["codomain_size"], r["deficit"]), (16777215, 16773120, 4095)
        )
        self.assertEqual(r["minimum_extra_bits"], 1)
        self.assertEqual(r["two_element_fibers"], 4095)

    def test_all_4095_fibers_and_inverse(self):
        rows = []
        for x in range(1, 4096):
            a = chart(x, 0)
            b = chart(0, x)
            self.assertEqual(a[:2], b[:2])
            self.assertNotEqual(a[2], b[2])
            self.assertEqual(inverse(*a), (x, 0))
            self.assertEqual(inverse(*b), (0, x))
            rows.extend(((x, 0, 0), (0, x, 0)))
        self.assertEqual(len(verify_fixed_chart_context(rows)["collisions"]), 4095)

    def test_small_width_exhaustive_fibers(self):
        for h in range(1, 6):
            q = 1 << h
            mapped = {}
            for x in range(q):
                for y in range(q):
                    if x == y == 0:
                        continue
                    a = chart(x, y, h)
                    self.assertEqual(inverse(*a, h), (x, y))
                    mapped[a[:2]] = mapped.get(a[:2], 0) + 1
            r = cardinality_bound(h)
            self.assertEqual(len(mapped), r["codomain_size"])
            self.assertEqual(sum(v == 2 for v in mapped.values()), r["two_element_fibers"])
            self.assertEqual(sum(v == 1 for v in mapped.values()), r["singleton_fibers"])

    def test_restricted_domain_and_context_can_separate(self):
        a = verify_fixed_chart_context([(x, 0, 0) for x in range(1, 4096)])
        b = verify_fixed_chart_context(
            [(x, 0, 0) for x in range(1, 4096)] + [(0, x, 1) for x in range(1, 4096)]
        )
        self.assertEqual(a["status"], "INJECTIVE_ON_ENUMERATED_PANEL_ONLY")
        self.assertEqual(b["status"], "INJECTIVE_ON_ENUMERATED_PANEL_ONLY")
        self.assertFalse(a["legal_domain_complete"])
        self.assertFalse(b["legal_domain_complete"])

    def test_hmr_drop_does_not_restore(self):
        for x in (1, 4095, 1024):
            r = hmr_drop_counterexample(x)
            self.assertEqual(r["branch_coefficients"], [[1, 1], [1, -1]])
            self.assertEqual(r["rank_each_branch"], 1)
            self.assertFalse(r["reversible_with_only_normalized_pair_and_classical_HMR_outcome"])

    def test_arbitrary_candidate_negative_controls(self):
        for rows, reason in (
            ([(1, 0, 0, 1, 0, 0), (0, 1, 0, 1, 0, 0)], "COLLISION"),
            ([(0, 1, 0, 0, 1, 0)], "ENCODING_CONTRACT_VIOLATION"),
            ([(0, 1, 0, 1, 0, 1)], "ENCODING_CONTRACT_VIOLATION"),
        ):
            r = verify_gauge_free_panel(rows)
            self.assertEqual(r["status"], "FALSIFIED")
            self.assertEqual(r["counterexamples"][0]["status"], reason)
        r = verify_gauge_free_panel([(1, 0, 0, 1, 0, 0), (0, 1, 1, 1, 0, 1)])
        self.assertEqual(r["status"], "INJECTIVE_ON_ENUMERATED_PANEL_ONLY")
        self.assertFalse(r["phase_certified"])

    def test_unhashable_contexts_rejected(self):
        for context in ([], ([],), {"mutable": "mapping"}):
            with self.assertRaisesRegex(ValueError, "context must be immutable"):
                verify_fixed_chart_context([(1, 0, context)])
            with self.assertRaisesRegex(ValueError, "context must be immutable"):
                verify_gauge_free_panel([(1, 0, 0, 1, 0, context)])
        # Equal hashable context must remain a genuine collision witness.
        result = verify_fixed_chart_context([(1, 0, ("x",)), (0, 1, ("x",))])
        self.assertEqual(result["status"], "COLLISION")

    def test_invalid_images_rejected(self):
        for t in ((0, 0, 0), (1, 1, 1), (1, 0, 2)):
            with self.assertRaises(ValueError):
                inverse(*t)


if __name__ == "__main__":
    unittest.main()
