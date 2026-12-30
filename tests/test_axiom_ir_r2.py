"""Independent R2 receipt controls; no proposer code imported by unit tests."""

import copy
import json
import unittest
from pathlib import Path

from apedp_dyn.axiom_ir_certificate import verify_ff
from scripts.verify_axiom_ir_legal_chart import EXPECTED, gf_mul, rs_syndromes
from scripts.verify_axiom_ir_r2_public_joint import sweep

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/quantum_compilation"


def load(name):
    return json.loads((ROOT / name).read_text())


def rank(rows):
    basis = {}
    for x in rows:
        while x:
            k = x.bit_length() - 1
            if k in basis:
                x ^= basis[k]
            else:
                basis[k] = x
                break
    return len(basis)


class LegalChart(unittest.TestCase):
    def test_gf_and_sources(self):
        self.assertEqual(gf_mul(2048, 2), 83)
        self.assertEqual(rs_syndromes([(0, 33)]), [33] * 70)
        x = rs_syndromes([(1, 1)])
        self.assertEqual(x[0], 2)
        self.assertEqual(x[1], 4)
        for err in ([(0, 0)], [(1, 1), (1, 3)], [(4095, 1)], [(i, 1) for i in range(36)]):
            with self.assertRaises(ValueError):
                rs_syndromes(err)

    def test_same_witness_three_seeds_and_native(self):
        r = load("axiom_ir_r2_legal_chart_panel.json")
        self.assertEqual(r["source_sha256"], EXPECTED)
        self.assertEqual(r["prefix"]["prefix_exclusive_event"], 15160278)
        self.assertEqual(r["status"], "FALSIFIED_ON_LEGAL_RS_WORD")
        for p in r["panels"]:
            self.assertTrue(p["native_basis_replay_matches"])
            self.assertTrue(p["flag_matches_low_zero"])
            self.assertEqual(p["forbidden_high_msb_count"], 13)
            w = p["first_counterexample"]
            self.assertEqual((w["low"], w["high"], w["flag"]), (966, 3208, 0))
            self.assertEqual(rs_syndromes([tuple(t) for t in w["sparse_errors"]]), w["syndromes"])
            self.assertTrue(w["low"] and w["high"] & 2048)
        self.assertFalse(r["global_width_claimed"])

    def test_high_weight_affine_rank_and_full_control(self):
        r = load("axiom_ir_r2_legal_chart_high_panel.json")
        self.assertTrue(all(len(e) in (34, 35) for e in r["panel_cases"]))
        self.assertFalse(r["full_decoder_control"]["value_errors"])
        self.assertFalse(r["full_decoder_control"]["phase_errors"])
        for p in r["panels"]:
            self.assertTrue(p["native_basis_replay_matches"])
            self.assertEqual(p["forbidden_high_msb_count"], 40)
            self.assertTrue(all(x and not g for x, y, g in p["carry_rows"]))
            y = [y for x, y, g in p["carry_rows"]]
            z = [(x << 12) | y for x, y, g in p["carry_rows"]]
            self.assertEqual(rank([v ^ y[0] for v in y]), 12)
            self.assertEqual(rank([v ^ z[0] for v in z]), 24)
            # If every high bit could be reserved, rank would be <12.
            self.assertEqual(rank([0] * 64), 0)
        self.assertFalse(r["official_score_run"])

    def test_extended_quadratic_rank_and_rare_chart(self):
        from scripts.verify_axiom_ir_chart_rank_extended import features_rank

        r = load("axiom_ir_r2_extended_rank_panel.json")
        self.assertEqual(len(r["rows"]), 512)
        ordinary = [(x << 12) | y for x, y, g in r["rows"] if x and not g]
        self.assertEqual(len(ordinary), 511)
        self.assertEqual(features_rank([v & 4095 for v in ordinary], 12, 2), 78)
        self.assertEqual(features_rank(ordinary, 24, 2), 300)
        self.assertTrue(all(b["native_equals_runtime"] for b in r["batch_controls"]))
        self.assertEqual(len(r["rare_chart_one_nonzero_high"]), 1)
        w = r["rare_chart_one_nonzero_high"][0]
        self.assertEqual(w["x"], 0)
        self.assertGreater(w["y"], 0)
        self.assertEqual(w["flag"], 1)
        self.assertEqual(rs_syndromes([tuple(t) for t in w["error_word"]]), w["syndromes"])
        self.assertFalse(r["global_width_claimed"])

    def test_bounded_phase_consumer_scope(self):
        r = load("axiom_ir_r2_phase_consumer_certificate.json")
        self.assertEqual(sum(v["basis_assignments"] for v in r["GF8_full_basis"]), 86016)
        self.assertEqual(len(r["GF4096_exact_shared_macro"]), 4)
        self.assertEqual(len(r["GF4096_full_consumer_finite_panel_only"]), 9)
        self.assertTrue(r["omitted_gate_negative_rejected"])
        self.assertFalse(r["actual_source_contract_proven"])
        self.assertFalse(r["global_width_claimed"])

    def test_existing_panel_full_cubic_half_ranks(self):
        from scripts.verify_axiom_ir_r2_cubic import run

        r = run(ROOT / "axiom_ir_r2_extended_rank_panel.json")
        self.assertEqual(r, load("axiom_ir_r2_cubic_rank_certificate.json"))
        self.assertEqual(r["ranks"]["high"]["affine_rank"], 298)
        self.assertEqual(r["ranks"]["low"]["affine_rank"], 298)
        self.assertEqual(r["ranks"]["pair"]["affine_rank"], 510)
        self.assertEqual(r["ranks"]["pair"]["remaining_kernel_dimension"], 1814)
        self.assertEqual(r["constant_rows_negative_rank"], 0)
        self.assertFalse(r["source_legal_domain_complete"])

    def test_interval_sweep_overlap_and_alias_rejected(self):
        r = sweep([[1, 0, 9], [2, 4, 10]], 3, 11)
        self.assertEqual(r["distinct_peak_coordinates_relieved"], 7)
        self.assertEqual(r["wire_event_coordinates_relieved"], 12)
        self.assertEqual(r["max_simultaneous_virtual"], 2)
        with self.assertRaises(ValueError):
            sweep([[1, 0, 9], [1, 4, 10]], 3, 11)

    def test_local_joint_receipt(self):
        r = load("axiom_ir_r2_joint_certificate.json")
        self.assertEqual(len(r["rows"]), 10)
        self.assertEqual(sum(row["distinct_peak_coordinates_relieved"] for row in r["rows"]), 691)
        self.assertEqual(sum(row["wire_event_coordinates_relieved"] for row in r["rows"]), 6822)
        self.assertEqual(max(row["max_simultaneous_virtual"] for row in r["rows"]), 24)
        self.assertTrue(r["removed_clean_premise_rejected"])
        self.assertFalse(r["global_width_claimed"])


class Fields(unittest.TestCase):
    def test_r21_exact_arithmetic_depth_portfolio(self):
        from scripts.verify_axiom_ir_r2_depth import depth_certificate

        root = ROOT / "axiom_ir_r21_inputs"
        p = json.loads((root / "depth-portfolio.json").read_text())
        for name, row in p["separate_fixed_gate_sources"].items():
            with self.subTest(name=name):
                source = json.loads((ROOT / "axiom_ir_r2_inputs" / row["source_file"]).read_text())
                candidate = json.loads((root / row["payload_file"]).read_text())
                layers = json.loads((root / (name + "-layers.json")).read_text())["layers"]
                r = depth_certificate(source, candidate, layers)
                self.assertEqual(r["candidate_payload_sha256"], row["payload_canonical_sha256"])
                self.assertEqual(r["candidate_depth"], row["selected_depth"])
                self.assertEqual(r["source_fixed_order_depth"], row["source_depth"])
                self.assertEqual(r["combined_lower_bound"], row["lower_bounds"]["combined"])
                self.assertEqual(r["noncommutation_edges"], row["dependency_edges"])
                bad = copy.deepcopy(layers)
                bad[0].append(bad[-1][0])
                with self.assertRaises(ValueError):
                    depth_certificate(source, candidate, bad)
                self.assertFalse(r["physical_hardware_depth_claimed"])
        self.assertEqual(p["selected_depth_sum"], 348)
        self.assertEqual(p["prior_depth_sum"], 565)

    def test_four_actual_r2_primitives_and_omissions(self):
        for name, cx, ccx in (
            ("gf12-block-mul", 378, 42),
            ("gf12-exact-small-mul", 371, 42),
            ("gf12-r2-final-mul", 370, 42),
            ("gf24-block-mul", 1812, 99),
            ("gf24-exact-small-mul", 1797, 99),
            ("gf24-r2-final-mul", 1760, 99),
        ):
            with self.subTest(name=name):
                f = ROOT / "axiom_ir_r2_inputs" / (name + ".json")
                a = json.loads(f.read_bytes())
                r = verify_ff(a)
                self.assertEqual(r["resources"]["cx"], cx)
                self.assertEqual(r["resources"]["ccx"], ccx)
                self.assertEqual(r["resources"]["scratch"], 0)
                self.assertEqual(r["basis_pairs"], r["degree"] ** 2)
                b = copy.deepcopy(a)
                g = b["gates"].pop(0)
                b["resources"][g[0].lower()] -= 1
                with self.assertRaisesRegex(
                    ValueError, "compiled arbitrary-input or exact phase mismatch"
                ):
                    verify_ff(b)


if __name__ == "__main__":
    unittest.main()
