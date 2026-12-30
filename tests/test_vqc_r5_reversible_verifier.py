import unittest

from apedp_dyn.vqc_batch_verifier import (
    verify_reversible_synthesis,
    verify_reversible_window_splices,
)


class ReversibleProofTests(unittest.TestCase):
    def test_exact_and_reject(self):
        self.assertEqual(
            verify_reversible_synthesis(3, [["CX", 0, 1], ["CX", 0, 1]], [])[
                "basis_labels_checked"
            ],
            8,
        )
        for g in ([["H", 0]], [["X", 0]], [["T", 1]]):
            with self.assertRaises(ValueError):
                verify_reversible_synthesis(3, g, [])

    def test_window(self):
        a = [["H", 0], ["CX", 0, 2], ["CX", 0, 2], ["T", 1]]
        b = [["H", 0], ["T", 1]]
        sp = [{"start": 1, "end": 3, "wires": [0, 2], "candidate": []}]
        self.assertTrue(verify_reversible_window_splices(3, a, b, sp)["coherent_unitary_equality"])
        with self.assertRaises(ValueError):
            verify_reversible_window_splices(3, a, b[:-1], sp)


if __name__ == "__main__":
    unittest.main()
