import unittest

import numpy as np

from apedp_dyn.ensemble_certificate import verify_ensembles
from apedp_dyn.phase_contract import certify_phase
from apedp_dyn.pivot_certificate import lower_macros
from apedp_dyn.support_certificate import (
    support_coefficients,
    verify_elimination,
    verify_multiplicity,
)


class ProofContractTests(unittest.TestCase):
    def test_support_coefficients(self):
        self.assertEqual(support_coefficients(7, 3), [0, 0, 0, 1])
        for m in range(1, 50):
            for t in range(1, m + 1):
                verify_multiplicity(m, t, support_coefficients(m, t))
        with self.assertRaises(ValueError):
            verify_multiplicity(7, 2, [0, 0, 1])

    def test_matrix_certificate(self):
        self.assertTrue(verify_elimination([3, 2], 2, [("CX", 0, 1)]))
        with self.assertRaises(ValueError):
            verify_elimination([3, 2], 2, [])

    def test_phase_context(self):
        lines = ["CCX q0 q1 q2", "Z q2 if b0", "HMR q2 b1", "CZ q0 q1 if b1"]
        tb = {x: int(x == 3) for x in range(4)}
        self.assertTrue(certify_phase(lines, 2, 1, tb)["status"].startswith("EXACT"))
        self.assertEqual(
            certify_phase(lines[:-1], 2, 1, tb)["reason"], "uncancelled measurement phase"
        )
        self.assertEqual(certify_phase(lines[:1] + lines[2:], 2, 1, tb)["mask"], 1)
        self.assertEqual(certify_phase(["NEG"], 2, 1, {0: 0})["reason"], "unconditional phase")

    def test_pivot_macro(self):
        lines = [
            "BIT_STORE0 b1",
            "BIT_STORE1 b1 if b0",
            "PUSH_CONDITION if b1",
            "CCZ q0 q1 q2",
            "POP_CONDITION",
        ]
        rec = {"start": 0, "end": 5, "flags": [0, 1], "data": [2], "masks": [0], "temp": 1}
        lower, _proof = lower_macros(lines, [rec], 1)
        self.assertEqual(lower, ["CCZ q0 q1 q2 if b0"])
        bad = lines[:]
        bad[3] = "CX q2 q0"
        with self.assertRaises(ValueError):
            lower_macros(bad, [rec], 1)
        with self.assertRaises(ValueError):
            lower_macros([*lines, "Z q0 if b1"], [rec], 1)
        with self.assertRaises(ValueError):
            lower_macros(lines[1:], [dict(rec, end=4)], 1)

    def test_independent_helstrom(self):
        A = np.eye(2) / np.sqrt(2)
        B = np.array([[1, 1], [1, -1]]) / 2
        rho = A @ A.T
        sigma = B @ B.T
        v = verify_ensembles(rho, sigma, A, B)
        self.assertAlmostEqual(v["gap"], 0)
        self.assertAlmostEqual(v["helstrom_success"], (1 + np.sqrt(0.5)) / 2)


if __name__ == "__main__":
    unittest.main()
