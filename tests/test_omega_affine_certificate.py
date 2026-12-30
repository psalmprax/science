import unittest

from apedp_dyn.omega_affine_certificate import falsify_affine, prove_distances


class CertificateTests(unittest.TestCase):
    def test_two_wire_complete_graph(self):
        d = {(1, 2): 0, (1, 3): 1, (3, 2): 1, (2, 3): 2, (3, 1): 2, (2, 1): 3}
        p = prove_distances(2, d)
        self.assertEqual(p["diameter"], 3)
        self.assertEqual(p["edge_checks"], 12)
        d[(2, 1)] = 2
        with self.assertRaises(ValueError):
            prove_distances(2, d)

    def test_counterexample(self):
        c = {"rows": (1, 2), "offset": 0, "phase_mask": 0, "phase_constant": 0}
        self.assertEqual(falsify_affine(2, c, lambda x: (x, 0))["status"], "EXACT_AFFINE_MODEL")
        self.assertEqual(falsify_affine(2, c, lambda x: (x, int(x == 3)))["input"], 3)
