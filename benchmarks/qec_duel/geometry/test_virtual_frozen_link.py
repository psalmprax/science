"""Cross-check the encoded simulator and the immutable extraction benchmark."""

import json
import unittest
from pathlib import Path

from encoded_virtual import schedule_branches
from replay_qec_extraction_benchmark import verify_identity

D = Path(__file__).parent


class FrozenVirtualLink(unittest.TestCase):
    def test_exact_frozen_code_and_actual_extraction_schedules(self):
        manifest = verify_identity()
        arm = manifest["arms"]["candidate"]
        encoded = json.loads((D / "encoded-virtual.json").read_text())
        self.assertEqual(encoded["source_head"], manifest["source_commit"])
        self.assertEqual(encoded["extraction_basis"], arm["basis"])
        self.assertEqual((encoded["physical_data_qubits"], encoded["logical_qubits"]), (15, 3))
        self.assertEqual(set(map(str, arm["seeds"])), set(encoded["ideal_schedule_branch_checks"]))
        for seed, layers in zip(arm["seeds"], arm["schedules"], strict=False):
            self.assertEqual(
                schedule_branches(tuple(arm["basis"]), layers),
                encoded["ideal_schedule_branch_checks"][str(seed)],
            )
        self.assertEqual(encoded["matched_syndrome_samples"], 991)
        self.assertLess(encoded["maximum_recovery_phase_aligned_vector_norm_error"], 1e-10)


if __name__ == "__main__":
    unittest.main()
