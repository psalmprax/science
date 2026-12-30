import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.artcog_source_audit import audit

ROOT = Path(__file__).resolve().parents[1] / "lean_checked"


class SourceAuditTests(unittest.TestCase):
    def test_pinned_source(self):
        result = audit(ROOT)
        self.assertEqual(result["verdict"], "source_text_matches")
        self.assertEqual(len(result["claims"]), 15)
        self.assertIsNone(result["proof_verdict"])
        self.assertFalse(result["elaborated_export_verified"])

    def mutate(self, file, old, new):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d) / "lean"
            shutil.copytree(ROOT, r)
            p = r / file
            p.write_text(p.read_text().replace(old, new, 1))
            return audit(r)

    def test_changed_assumption(self):
        r = self.mutate(
            "ApedpChecked/Holdout.lean",
            "(within : s.inspectors.length ≤ budget)",
            "(within : s.inspectors.length < budget)",
        )
        self.assertEqual(r["verdict"], "review_required")
        self.assertTrue(
            any(
                x["claim"] == "budget_is_respected"
                and x["statement_status"] == "changed_or_missing"
                for x in r["claims"]
            )
        )

    def test_definition_drift_even_same_statements(self):
        r = self.mutate(
            "ApedpChecked/Promotion.lean", "if t.halted then none", "if false then none"
        )
        self.assertEqual(r["verdict"], "review_required")
        self.assertTrue(all(x["statement_status"] == "matching_text" for x in r["claims"]))

    def test_toolchain_pin(self):
        r = self.mutate("lean-toolchain", "v4.24.0", "v4.25.0")
        self.assertFalse(r["toolchain_pinned"])
        self.assertEqual(r["verdict"], "review_required")

    def test_missing_source(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(audit(d)["verdict"], "review_required")
