import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "quantum_compilation"


def load(name):
    return json.loads((ROOT / f"virtual_vqc_{name}_r1.json").read_text())


class IndependentReceipts(unittest.TestCase):
    def test_exact_challenger_coverage(self):
        d = load("exact_challenger")
        self.assertEqual(len(d["cases"]), 52)
        self.assertEqual(len({r["circuit_sha256"] for r in d["cases"]}), 52)
        self.assertFalse(d["quantum_advantage_claimed"])
        self.assertFalse(d["arbitrary_large_universal_simulation_proven"])
        self.assertEqual(
            d["results"]["gtc"]["statuses"], {"EXACT_MATCH": 45, "EXPLICIT_RESOURCE_LIMIT": 7}
        )
        for backend, count in (("gtc-factored", 1576), ("scientia", 1992), ("loop-cached", 890)):
            self.assertEqual(d["results"][backend]["statuses"], {"EXACT_MATCH": 52})
            self.assertEqual(d["results"][backend]["exact_query_matches"], count)
        self.assertEqual(d["results"]["loop-rewrite"]["bounded_full_basis_checks"], 3032)
        for sha in d["backend_source_file_sha256"].values():
            self.assertRegex(sha, r"^[0-9a-f]{64}$")

    def test_component_sampling_and_scope(self):
        d = load("component_readout")
        self.assertEqual(len(d["small_rows"]), 35)
        self.assertEqual(sum(r["basis_count"] for r in d["small_rows"]), 3032)
        self.assertEqual(sum(r["verified_table_entries"] for r in d["small_rows"]), 1222)
        self.assertTrue(d["width_cap_sequential_fallback_exact"])
        self.assertTrue(d["cache_invalidated_after_gate"])
        self.assertFalse(d["quantum_advantage_claimed"])
        for r in d["large_structured"]:
            self.assertEqual(
                (r["width"], r["table_entries"], r["odd_parity_samples"]), (128, 256, 0)
            )
            self.assertLess(r["max_per_pair_absolute_standard_deviations"], 5)

    def test_cache_fail_closed(self):
        d = load("portfolio_controls")
        self.assertEqual(d["hard_cap_control"]["low_cap_status"], "BOUNDED_STOP")
        self.assertEqual(d["hard_cap_control"]["high_cap_status"], "EXACT")
        for r in d["cases"][:2]:
            self.assertTrue(r["source_and_returned_result_mutation_preserved"])
            self.assertEqual(r["identical_factor_reuses"], r["n"] - 1)


if __name__ == "__main__":
    unittest.main()
