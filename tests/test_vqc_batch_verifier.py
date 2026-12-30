import unittest
from copy import deepcopy

from apedp_dyn.vqc_batch_verifier import (
    DenseBatchOracle,
    RepeatedLinearOracle,
    verify_monomial_suffix,
)
from apedp_dyn.vqc_exact_oracle import E0, DenseExact
from scripts.verify_vqc_r4_batch import repeated


class ExactBatchChecks(unittest.TestCase):
    def test_exact_all_paulis_and_snapshot(self):
        gates = [["H", 0], ["T", 0], ["CX", 0, 1], ["H", 2], ["CCZ", 0, 1, 2], ["Y", 1]]
        d = DenseExact(3).run(gates)
        v = DenseBatchOracle(d, max_cached_flips=2)
        for x in range(8):
            for z in range(8):
                p = [
                    (q, "Y" if (x & z) >> q & 1 else "X" if x >> q & 1 else "Z")
                    for q in range(3)
                    if (x | z) >> q & 1
                ]
                self.assertEqual(v.pauli_masks(x, z), d.pauli(p))
        self.assertLessEqual(v.stats()["cached_flips"], 2)
        self.assertEqual(v.marginal([2, 0]), d.marginal([2, 0]))
        before = v.basis_probabilities(range(8))
        d.apply(["H", 1])
        self.assertEqual(before, v.basis_probabilities(range(8)))

    def test_repeat_source_binding_and_phase(self):
        g, c, b = repeated(6)
        o = RepeatedLinearOracle(6, g, c, b)
        d = DenseExact(6).run(g)
        self.assertEqual([o.amplitude(i) for i in range(64)], d.v)
        self.assertEqual(o.marginal([4, 1, 3]), d.marginal([4, 1, 3]))
        for mutant in ("projection", "duplicate", "cross", "tail", "missing", "phase"):
            a, k, h = deepcopy(g), c, deepcopy(b)
            if mutant == "projection":
                h[0]["gates"].reverse()
            elif mutant == "duplicate":
                h[0]["wires"][0] = h[1]["wires"][0]
            elif mutant == "cross":
                a.insert(k, ["CX", h[0]["wires"][0], h[1]["wires"][0]])
                k += 1
            elif mutant == "tail":
                a.append(["H", 0])
            elif mutant == "missing":
                h.pop()
            elif mutant == "phase":
                a[0] = ["T", a[0][1]]
            with self.subTest(mutant=mutant), self.assertRaises(ValueError):
                RepeatedLinearOracle(6, a, k, h)

    def test_monomial_suffix_query_transport(self):
        pre = [["H", 0], ["T", 0], ["H", 1], ["CCZ", 0, 1, 2]]
        tail = [["Y", 2], ["CCX", 0, 1, 2], ["T", 2], ["SWAP", 0, 2]]
        # Compute transport by a separate dense basis vector for every input.
        mapping = {}
        for i in range(8):
            d = DenseExact(3, initial_basis=i).run(tail)
            j = next(j for j, a in enumerate(d.v) if a != E0)
            mapping[j] = i
        self.assertEqual(
            verify_monomial_suffix(
                3, pre + tail, pre, tail, list(range(8)), [mapping[i] for i in range(8)]
            )["status"],
            "EXACT_BASIS_ONLY_MONOMIAL_SUFFIX",
        )
        for a, b, c, m in (
            (pre + tail, pre, tail, [0] * 8),
            (pre + tail, pre, tail[:-1], [mapping[i] for i in range(8)]),
            ([*pre, ["H", 2]], pre, [["H", 2]], list(range(8))),
        ):
            with self.assertRaises(ValueError):
                verify_monomial_suffix(3, a, b, c, list(range(8)), m)

    def test_resource_guards(self):
        with self.assertRaises(ValueError):
            DenseBatchOracle(DenseExact(1), max_cached_flips=65)
        with self.assertRaises(ValueError):
            RepeatedLinearOracle(4097, [], 0, [])
        with self.assertRaises(ValueError):
            verify_monomial_suffix(1, [], [], [], [0] * 65537, [0] * 65537)
        v = DenseBatchOracle(DenseExact(1))
        with self.assertRaises(ValueError):
            v.pauli_masks(2, 0)


if __name__ == "__main__":
    unittest.main()
