import json
import unittest
from pathlib import Path

import numpy as np
from css_subspace_search import basis, distances, eval_sub, masses, subspaces
from grassl_verify import GEN, SELECTED, verify_structure
from orient_search import evaluate, orient


class TestGeometry(unittest.TestCase):
    def test_subspace_count_and_finalist(self):
        x = json.loads((Path(__file__).parent / "subspace-receipt.json").read_text())
        self.assertEqual(len(subspaces), 11811)
        space = tuple(x["top5"][0]["space"])
        self.assertIn(space, subspaces)
        self.assertEqual(distances(space)[:2], (5, 3))
        self.assertAlmostEqual(
            eval_sub(space, masses(0.001), masses(0.0001))[0], x["best"], places=14
        )

    def test_orientation_equivalence(self):
        selected = json.loads((Path(__file__).parent / "orient-receipt.json").read_text())[
            "selected"
        ]
        g = tuple(orient(GEN, np.asarray(selected["orientation"], dtype=np.int8)))
        self.assertEqual(g, SELECTED)
        self.assertEqual(len(verify_structure(g)), 4096)
        self.assertLess(
            evaluate(np.asarray(selected["orientation"])), evaluate(np.zeros(15, dtype=np.int8))
        )

    def test_minimum_check_weight_basis(self):
        span = verify_structure(SELECTED)
        wt = lambda x: ((x & 32767) | (x >> 15)).bit_count()
        chosen = []
        for r in sorted(span - {0}, key=lambda r: (wt(r), r)):
            if len(basis([*chosen, r], 30)) > len(chosen):
                chosen.append(r)
            if len(chosen) == 12:
                break
        self.assertEqual(sum(map(wt, chosen)), 96)
        self.assertEqual(verify_structure(chosen), span)


if __name__ == "__main__":
    unittest.main()
