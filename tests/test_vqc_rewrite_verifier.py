import unittest

from apedp_dyn.vqc_rewrite_verifier import (
    digest,
    local_equivalent,
    verify_components,
    verify_rewrite,
)


class RewriteCertificate(unittest.TestCase):
    def fixture(self):
        source = [
            ["H", 0],
            ["CX", 1, 0],
            ["H", 0],
            ["T", 2],
            ["Z", 3],
            ["TDG", 2],
            ["SWAP", 0, 3],
            ["H", 0],
            ["H", 0],
        ]
        mapped = [*source[:6], ["H", 3], ["H", 3]]
        selected = [["CZ", 0, 1], ["Z", 3]]
        perm = [3, 1, 2, 0]
        return {
            "schema": "axiom.virtual-rewrite/v1",
            "n": 4,
            "source": source,
            "mapped": mapped,
            "output_permutation": perm,
            "steps": [
                {"kind": "color", "indices": [0, 1, 2], "replacement": [["CZ", 0, 1]]},
                {"kind": "phase", "indices": [1, 3], "replacement": []},
                {"kind": "cancel", "indices": [2, 3], "replacement": []},
            ],
            "selected": selected,
            "source_id": digest(source),
            "candidate_id": digest([selected, perm]),
            "truncated": False,
        }

    def test_exact_local_proof(self):
        self.assertTrue(local_equivalent([("T", 0), ("TDG", 0)], []))
        self.assertFalse(local_equivalent([("X", 0), ("Z", 0)], [("Z", 0), ("X", 0)]))
        r = verify_rewrite(self.fixture())
        self.assertEqual(r["selected_gates"], 2)
        self.assertEqual(r["rewrite_counts"], {"cancel": 1, "phase": 1, "color": 1})

    def test_mutated_rewrite_rejected(self):
        for fault in ("perm", "step", "phase", "digest", "source"):
            r = self.fixture()
            if fault == "perm":
                r["output_permutation"] = [0, 1, 2, 3]
            elif fault == "step":
                r["steps"][0]["replacement"] = [["CX", 0, 1]]
            elif fault == "phase":
                r["steps"][1]["replacement"] = [["T", 2]]
            elif fault == "digest":
                r["candidate_id"] = "0" * 64
            else:
                r["source"][0] = ["Z", 0]
            with self.assertRaises(ValueError):
                verify_rewrite(r)

    def test_components_and_negative(self):
        gates = [["H", 3], ["CX", 3, 1], ["T", 2]]
        c = [
            {"wires": [3, 1], "gates": [["H", 0], ["CX", 0, 1]]},
            {"wires": [2], "gates": [["T", 0]]},
            {"wires": [0], "gates": []},
        ]
        r = verify_components(4, gates, c)
        self.assertTrue(r["local_projection_checked"])
        for bad in (
            [{"wires": [0, 1, 2], "gates": []}, {"wires": [3], "gates": []}],
            [
                {"wires": [3, 1], "gates": [["CX", 0, 1], ["H", 0]]},
                {"wires": [2], "gates": [["T", 0]]},
                {"wires": [0], "gates": []},
            ],
            [{"wires": [3, 1], "gates": []}, {"wires": [3, 2], "gates": []}],
        ):
            with self.assertRaises(ValueError):
                verify_components(4, gates, bad)


if __name__ == "__main__":
    unittest.main()
