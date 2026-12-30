"""Independent numerical and exact regression controls for encoded virtual QEC."""

import json
import unittest
from pathlib import Path

import numpy as np
from encoded_virtual import N, logical_pairs, pauli_mul, run, schedule_branches, signed

D = Path(__file__).parent


class VirtualCode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads((D / "minimum-y-basis-degree7.json").read_text())["higher_order"]
        cls.rows = cls.raw["basis"]
        cls.layers = cls.raw["portfolio"]["all"][0]["schedule"]
        cls.result = run()

    def test_code_and_recovery(self):
        r = self.result
        self.assertEqual(
            (r["physical_data_qubits"], r["logical_qubits"], r["physical_complex_amplitudes"]),
            (15, 3, 32768),
        )
        self.assertEqual(r["unique_syndromes"], 991)
        self.assertEqual(r["matched_syndrome_samples"], 991)
        self.assertLess(r["maximum_recovery_phase_aligned_vector_norm_error"], 1e-10)
        self.assertEqual(r["negative_control_wrong_recovery_code_probability"], 0)

    def test_algorithms(self):
        r = self.result
        self.assertEqual(r["logical_gate_steps_compared"], 400)
        self.assertLess(r["max_logical_amplitude_difference"], 1e-10)
        self.assertLess(r["qft"]["max_amplitude_difference"], 1e-10)
        self.assertAlmostEqual(r["grover"]["success_probability"], 121 / 128, places=11)
        self.assertAlmostEqual(r["examples"]["ghz"]["probabilities"][7], 0.5, places=11)

    def test_exact_schedule_and_mutation(self):
        self.assertEqual(
            self.result["ideal_schedule_branch_checks"], {"261226": 4096, "261234": 4096}
        )
        bad = [list(x) for x in self.layers]
        bad[0].append(bad[0][0])
        with self.assertRaises(ValueError):
            schedule_branches(self.rows, bad)
        # Swapping layers preserves every interaction but may corrupt relative controlled-P phases.
        bad = [list(x) for x in self.layers]
        bad[0], bad[1] = bad[1], bad[0]
        with self.assertRaises(ValueError):
            schedule_branches(self.rows, bad)

    def test_phase_and_bad_code(self):
        x, _z, y = 1, 1 << N, 1 | (1 << N)
        self.assertEqual(pauli_mul(signed(x), signed(y)), (0, 1, 1))
        self.assertEqual(pauli_mul(signed(y), signed(x)), (0, 1, 3))
        # Single-qubit elementary controlled-Y gate decomposition restricted to control=1.
        S = np.diag([1, 1j])
        X = np.array([[0, 1], [1, 0]])
        Y = np.array([[0, -1j], [1j, 0]])
        self.assertTrue(np.array_equal(S @ X @ S.conj().T, Y))
        self.assertTrue(np.array_equal(S @ S.conj().T, np.eye(2)))
        bad = list(self.rows)
        bad[-1] = bad[0]
        with self.assertRaises(ValueError):
            logical_pairs(bad)


if __name__ == "__main__":
    unittest.main()
