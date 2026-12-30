"""Frozen noisy extraction identity, schedule, mass and interval rejection controls."""

from __future__ import annotations

import copy
import shutil
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from replay_qec64_noisy_benchmark import (
    HERE,
    MANIFEST,
    audit_ticks,
    compare,
    fraction_digest,
    identity,
    map_mass,
    replay,
    verify_matrices,
)


class FrozenNoisyBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = identity()
        cls.r = cls.manifest["receipt"]

    def fixture(self, path):
        for name in [MANIFEST, *self.manifest["files"]]:
            shutil.copyfile(HERE / name, path / name)

    def test_manifest_and_receipt_mutation(self):
        for name in (MANIFEST, "qec64-noisy-extraction-final.json", "qec64_noisy_extraction.py"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                self.fixture(path)
                f = path / name
                f.write_bytes(f.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    identity(path)

    def test_wrong_logical_and_subgroup(self):
        altered = copy.deepcopy(self.r)
        altered["check_matrices"]["cyclic"]["logical_x"] = "0"
        with self.assertRaisesRegex(ValueError, "matrix mask"):
            verify_matrices(altered)
        altered = copy.deepcopy(self.r)
        altered["check_matrices"]["incumbent_combined"]["x"].reverse()
        with self.assertRaisesRegex(ValueError, "incumbent matrix changed"):
            verify_matrices(altered)

    def test_missing_idle_and_wrong_readout(self):
        from qec64_noisy_extraction import combined_circuit

        code = verify_matrices(self.r)["cyclic_combined"]
        ticks = combined_circuit(code, self.r["combined_layers"], 1)
        altered = copy.deepcopy(ticks)
        altered[0].pop(next(i for i, op in enumerate(altered[0]) if op[0] == "idle"))
        with self.assertRaisesRegex(ValueError, "idle location omitted"):
            audit_ticks(altered, code, 1)
        altered = copy.deepcopy(ticks)
        i = next(i for i, op in enumerate(altered[-1]) if op[0].startswith("read"))
        kind, q, bit = altered[-1][i]
        altered[-1][i] = (kind, q, bit + 1)
        with self.assertRaisesRegex(ValueError, "readout identity"):
            audit_ticks(altered, code, 1)

    def test_exact_toy_mass_and_digest(self):
        sigs = [(0, 0, [1, 1 | (1 << 63), 2]), (0, 1, [1]), (0, 2, [0, 1 << 63, 2])]
        _, bounds, exact = map_mass(sigs, 1, False)
        p = Fraction(1, 10**7)
        low = Fraction(10, 15) * p * (1 - p) ** 2
        tail = 1 - (1 - p) ** 3 - 3 * p * (1 - p) ** 2
        self.assertEqual(bounds[0]["single_fault_failure_units"], 10)
        self.assertEqual(exact[0]["lower_sha256"], fraction_digest(low))
        self.assertEqual(exact[0]["upper_sha256"], fraction_digest(low + tail))
        self.assertNotEqual(fraction_digest(low), fraction_digest(low + tail))
        # Invalid cardinality cannot masquerade as an exact mass partition.
        with self.assertRaisesRegex(ValueError, "cardinality"):
            map_mass([(0, 0, [1, 2])], 1, False)

    def test_overlap_or_channel_mismatch(self):
        old = {"p": 1e-8, "failure_lower": 0.1, "failure_upper": 0.2}
        new = {"p": 1e-8, "failure_lower": 0.03, "failure_upper": 0.1}
        with self.assertRaisesRegex(ValueError, "overlap"):
            compare(new, old)
        new["p"] = 1e-7
        with self.assertRaisesRegex(ValueError, "channel mismatch"):
            compare(new, old)

    def test_full_fourteen_row_replay(self):
        result = replay()
        self.assertEqual(result["status"], "FROZEN_RESEARCH_REFERENCE_REPLAYED")
        self.assertEqual(len(result["rows"]), 14)
        self.assertEqual(sum(r["fault_outcomes"] for r in result["rows"]), 361536)
        self.assertGreater(result["comparisons"]["incumbent_interleaved"][1], 42.48)
        self.assertGreater(result["comparisons"]["incumbent_combined"][1], 62.72)


if __name__ == "__main__":
    unittest.main()
