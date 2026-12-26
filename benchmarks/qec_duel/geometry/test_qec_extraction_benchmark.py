"""Mutation controls and full replay for the pinned extraction reference."""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from replay_qec_extraction_benchmark import (
    HERE,
    MANIFEST,
    assert_arm_receipt,
    compare,
    replay,
    verify_identity,
)


class FrozenExtractionBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = verify_identity()

    def fixture(self, target: Path) -> None:
        for name in [MANIFEST, *self.manifest["files"]]:
            shutil.copyfile(HERE / name, target / name)

    def test_pinned_manifest_rejects_modified_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            self.fixture(target)
            manifest = copy.deepcopy(self.manifest)
            manifest["arms"]["candidate"]["seeds"][0] += 1
            (target / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                verify_identity(target)

    def test_pinned_identity_rejects_modified_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            self.fixture(target)
            data = target / "minimum-y-basis-degree7.json"
            data.write_bytes(data.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "evidence hash mismatch"):
                verify_identity(target)

    def test_pinned_identity_rejects_modified_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            self.fixture(target)
            code = target / "elementary_temporal.py"
            code.write_bytes(code.read_bytes() + b"# altered validator\n")
            with self.assertRaisesRegex(ValueError, "evidence hash mismatch"):
                verify_identity(target)

    def test_recomputed_bounds_must_match_exactly(self) -> None:
        arm = self.manifest["arms"]["candidate"]
        mutant = copy.deepcopy(arm["expected"])
        mutant["bounds"][2]["failure_lower"] *= 1.00001
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            assert_arm_receipt(arm, mutant)

    def test_overlap_or_different_channel_is_not_improvement(self) -> None:
        old = self.manifest["arms"]["baseline"]["expected"]
        new = copy.deepcopy(self.manifest["arms"]["candidate"]["expected"])
        new["bounds"][3]["failure_upper"] = old["bounds"][3]["failure_lower"]
        with self.assertRaisesRegex(ValueError, "overlap or regression"):
            compare(old, new)
        new["bounds"][3]["p_location"] = 1e-4
        with self.assertRaisesRegex(ValueError, "channel mismatch"):
            compare(old, new)

    def test_full_two_arm_recomputation(self) -> None:
        result = replay()
        self.assertEqual(result["status"], "FROZEN_RESEARCH_REFERENCE_REPLAYED")
        self.assertEqual(result["arms"]["baseline"]["result"]["two_event_patterns"], 5122518)
        self.assertEqual(result["arms"]["candidate"]["result"]["two_event_patterns"], 4598106)
        self.assertEqual(result["arms"]["candidate"]["elementary_gates_per_round"], 126)
        self.assertGreater(result["conservative_improvement_percent"]["observed_only"], 7.6)
        self.assertGreater(result["conservative_improvement_percent"]["perfect_terminal"], 11.0)


if __name__ == "__main__":
    unittest.main()
