"""Mutation and exact-probability controls for the frozen allocated-64 reference."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from replay_qec64_cyclic_benchmark import (
    HERE,
    MANIFEST,
    compare,
    family_structure,
    identity,
    replay,
    selected_structure,
)


class CyclicFrozenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = identity()
        cls.r = cls.manifest["selected"]

    def fixture(self, path):
        for name in [MANIFEST, *self.manifest["files"]]:
            shutil.copyfile(HERE / name, path / name)

    def test_manifest_witness_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.fixture(path)
            mutated = copy.deepcopy(self.manifest)
            mutated["selected"]["logical_x_witness"] = "1"
            (path / MANIFEST).write_text(json.dumps(mutated))
            with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                identity(path)

    def test_source_and_receipt_mutation(self):
        for name in ("qec64_cyclic_css.py", "qec64-cyclic-css.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                self.fixture(path)
                f = path / name
                f.write_bytes(f.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "evidence hash mismatch"):
                    identity(path)

    def test_spectator_and_logical_witness_mutations(self):
        structure = family_structure(self.r["certificate"])
        for key, value in (
            ("allocated_data_qubits", 63),
            ("logical_x_witness", "1"),
            ("logical_z_witness", "0"),
        ):
            with self.subTest(key=key):
                altered = copy.deepcopy(self.r)
                altered[key] = value
                with self.assertRaises(ValueError):
                    selected_structure(altered, *structure)
        altered = copy.deepcopy(self.r)
        altered["z_stabilizers"][-1] = "1"
        with self.assertRaisesRegex(ValueError, "spectator"):
            selected_structure(altered, *structure)

    def test_wrong_consecutive_roots_rejected(self):
        cert = copy.deepcopy(self.r["certificate"])
        cert["x_roots"].remove(1)
        with self.assertRaisesRegex(ValueError, "missing consecutive roots"):
            family_structure(cert)

    def test_overlap_invalid_probability(self):
        for candidate, reference in (
            (Fraction(1, 10), Fraction(1, 10)),
            (Fraction(1, 9), Fraction(1, 10)),
            (Fraction(-1, 10), Fraction(1, 10)),
            (Fraction(0), Fraction(1, 10)),
        ):
            with self.assertRaisesRegex(ValueError, "invalid bound, overlap or regression"):
                compare(candidate, reference)

    def test_full_exact_replay(self):
        result = replay()
        self.assertEqual(result["status"], "FROZEN_RESEARCH_REFERENCE_REPLAYED")
        self.assertEqual(result["selectors"], 62)
        self.assertEqual(sum(result["patterns_by_weight"]), 637393)
        self.assertEqual(len(result["channels"]), 5)
        self.assertGreater(result["target_ratio"], 2.46875)
        self.assertTrue(
            all(Fraction(x["total_upper"]) < Fraction(x["reference"]) for x in result["channels"])
        )


if __name__ == "__main__":
    unittest.main()
