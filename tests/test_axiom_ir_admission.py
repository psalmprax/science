"""Actual multiplication receipts, constructed consumers, and negative controls."""

import json
import unittest
from pathlib import Path

from apedp_dyn.axiom_ir_admission import verify_phase_consumer
from apedp_dyn.axiom_ir_certificate import _digest

INPUT = Path(__file__).resolve().parents[1] / "benchmarks/quantum_compilation/axiom_ir_r1_inputs"


from scripts.replay_axiom_ir_admission import packet


class AdmissionTests(unittest.TestCase):
    def test_constructed_clean_consumers(self):
        for prefix, d in (("reference12", 12), ("actual24", 24)):
            with self.subTest(d=d):
                p, s = packet(prefix)
                r = verify_phase_consumer(p, expected_source_sha256=s)
                self.assertEqual(r["source_resources"]["width"], 3 * d)
                self.assertEqual(r["source_resources"]["peak_live_scratch"], d)
                self.assertEqual(r["candidate_resources"]["width"], 2 * d)
                self.assertEqual(r["candidate_resources"]["ccx"], 0)

    def test_dirty_consumer_corrected(self):
        p, s = packet("actual24", arbitrary=True, preserve_dirty_phase=True)
        r = verify_phase_consumer(p, expected_source_sha256=s)
        self.assertEqual(r["candidate_resources"]["width"], 72)
        self.assertEqual(r["source_resources"]["width"], 72)

    def test_dirty_consumer_uncompensated_rejected(self):
        p, s = packet("actual24", arbitrary=True)
        with self.assertRaisesRegex(ValueError, "consumer unitary mismatch"):
            verify_phase_consumer(p, expected_source_sha256=s)

    def test_plain_multiplication_substitution_rejected(self):
        p, _ = packet("reference12", arbitrary=True)
        mul = json.loads((INPUT / "reference12-mul.json").read_text())
        p["source"]["gates"] = mul["gates"]
        sid = _digest({"interface_width": p["interface_width"], "source": p["source"]})
        p["source_sha256"] = sid
        with self.assertRaisesRegex(ValueError, "consumer unitary mismatch"):
            verify_phase_consumer(p, expected_source_sha256=sid)

    def test_missing_proof_rejected(self):
        p, s = packet("reference12")
        p.pop("source")
        with self.assertRaisesRegex(ValueError, "complete consumer proof"):
            verify_phase_consumer(p, expected_source_sha256=s)

    def test_unpinned_source_rejected(self):
        p, s = packet("reference12")
        p["source"]["gates"].insert(12, ["X", 0])
        p["source_sha256"] = _digest(
            {"interface_width": p["interface_width"], "source": p["source"]}
        )
        with self.assertRaisesRegex(ValueError, "provenance"):
            verify_phase_consumer(p, expected_source_sha256=s)

    def test_phase_artifact_swap_rejected(self):
        p, s = packet("reference12")
        p["phase_artifact"] = json.loads((INPUT / "actual24-phase.json").read_text())
        with self.assertRaisesRegex(ValueError, "phase artifact provenance"):
            verify_phase_consumer(p, expected_source_sha256=s)

    def test_bad_placement_rejected(self):
        p, s = packet("reference12")
        p["placement"][0] = 1
        with self.assertRaisesRegex(ValueError, "placement"):
            verify_phase_consumer(p, expected_source_sha256=s)

    def test_unsupported_internal_dirty_or_measurement(self):
        for gate in (["ALLOC_DIRTY", 24], ["HMR", 0]):
            with self.subTest(gate=gate):
                p, s = packet("reference12")
                p["prefix"] = [gate]
                p["scratch_slots"] = 1
                with self.assertRaises(ValueError):
                    verify_phase_consumer(p, expected_source_sha256=s)

    def test_changed_phase_correction_rejected(self):
        p, s = packet("actual24", arbitrary=True, preserve_dirty_phase=True)
        p["suffix"].pop()
        with self.assertRaisesRegex(ValueError, "consumer unitary mismatch"):
            verify_phase_consumer(p, expected_source_sha256=s)


if __name__ == "__main__":
    unittest.main()
