import unittest

from apedp_dyn.quantum_invariants import Unsupported, discover


class QuantumInvariantTests(unittest.TestCase):
    def test_exact_clean_and_phase(self):
        inv = discover(
            tuple(range(4)), (3,), (("CCX", 0, 1, 3), ("Z", 3), ("CX", 3, 2), ("CCX", 0, 1, 3))
        )
        self.assertEqual(inv.zero_wires, (3,))
        self.assertEqual(dict(inv.deltas)[2], frozenset({3}))
        self.assertEqual(inv.phase, frozenset({3}))

    def test_bound(self):
        with self.assertRaises(Unsupported):
            discover(tuple(range(15)), (), ())
