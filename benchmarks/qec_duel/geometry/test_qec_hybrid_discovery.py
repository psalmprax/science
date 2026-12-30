import hashlib
import json
import math
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from qec64_k16_refine import (
    PAR,
    PX,
    SELECTOR,
    add_x_check,
    as_json,
    extension,
    hist,
    macwilliams,
    make_family,
    oracle64,
    zbound,
)
from qec_hybrid_joint import proxy

D = Path(__file__).parent
A = D / "qec_hybrid_artifacts"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class QECDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = json.loads((D / "qec-hybrid-discovery.json").read_text())
        cls.joint = json.loads((D / "qec-hybrid-joint.json").read_text())
        cls.refined = json.loads((D / "qec-hybrid-x6-refine.json").read_text())

    def test_artifacts_ranking_no_exact_mask_overlap(self):
        for r, name, joint in (
            (self.first, "qec-learned-panel.npz", False),
            (self.joint, "qec-joint-panel.npz", True),
        ):
            p = A / name
            self.assertEqual(sha(p), r["panel_sha256"])
            with np.load(p) as a:
                tr, va, te = [set(map(int, a[k])) for k in ("trainmask", "valmask", "testmask")]
                self.assertEqual((len(tr), len(va), len(te)), (3072, 768, 4096))
                self.assertFalse(tr & va or tr & te or va & te)
                z = a["test_labels"]
                objective = z + (proxy(a["low_x"])[len(tr) + len(va) :] if joint else 0)
                for k, v in r["results"].items():
                    ids = np.argsort(-a["pred_" + k], kind="stable")[:64]
                    self.assertEqual(list(ids), v["ranked_test_indices"])
                    self.assertEqual(v["evaluations"], 64)
                    chosen = sorted(ids, key=lambda i: (objective[i], a["testmask"][i]))
                    self.assertEqual(str(int(a["testmask"][chosen[0]])), v["best_mask"])
                    self.assertEqual(int(z[chosen[0]]), v["best_Z_units"])
                for c in r["certified"]:
                    i = list(map(int, a["testmask"])).index(int(c["mask"]))
                    self.assertEqual(int(z[i]), c["Z_units"])
                    self.assertEqual(
                        c["proposed_by"], [k for k, v in r["results"].items() if i in v["best_two"]]
                    )
                for v in r["training"].values():
                    self.assertEqual(sha(A / v["checkpoint"]), v["checkpoint_sha256"])
        with np.load(A / "qec-learned-panel.npz") as a, np.load(A / "qec-joint-panel.npz") as b:
            self.assertFalse(set(map(int, b["testmask"])) & set(map(int, a["testmask"])))
        self.assertEqual(self.joint["prior_receipt_sha256"], sha(D / "qec-hybrid-discovery.json"))

    def test_selected_masks_full_hist_and_independent_Z(self):
        base = add_x_check(make_family(PAR), SELECTOR)
        for r in (self.first, self.joint):
            c = r["selected"]
            code = extension(base, int(c["mask"]))
            self.assertEqual(as_json(code), {k: c[k] for k in as_json(code)})
            self.assertEqual(oracle64(code), c["Z_units"])
            B = c["X_dual_hist"]
            AA = macwilliams(B, 64)
            self.assertEqual(AA, c["X_classical_hist"])
            self.assertEqual(macwilliams(AA, 64), B)
            S = hist(code[0], 64)
            self.assertEqual(S, c["X_stabilizer_hist"])
            L = [a - b for a, b in zip(AA, S, strict=False)]
            self.assertEqual(L[:15], c["X_logical_weights_0_through_14"])
            self.assertEqual(c["virtual"]["recovery_cases"], 320)
            self.assertLess(c["virtual"]["max_infidelity"], 1e-12)
            self.assertTrue(c["virtual"]["undetectable_logical_control"])

    def test_exact_X6_refinement_and_scope(self):
        for k, r in self.refined["candidates"].items():
            c = next(v for v in self.joint["certified"] if v["mask"] == k)
            self.assertEqual(r["X_logical_counts_0_12"], c["X_logical_weights_0_through_14"][:13])
            self.assertTrue(
                all(
                    a <= b
                    for a, b in zip(r["X_new_counts_through7"], r["X_old_counts_1_7"], strict=False)
                )
            )
            xu = (
                1
                - sum(math.comb(64, w) * PX**w * (1 - PX) ** (64 - w) for w in range(8))
                + sum(
                    a * PX**w * (1 - PX) ** (64 - w)
                    for w, a in enumerate(r["X_new_counts_through7"], 1)
                )
            )
            self.assertEqual(xu, Fraction(r["exact_X_upper"]))
            _zl, zu = zbound(c["Z_units"], 64)
            self.assertEqual(Fraction(r["exact_upper"]), zu + xu - zu * xu)
            self.assertLess(Fraction(r["exact_upper"]), Fraction(r["source_exact_upper"]))
            self.assertFalse(r["strict_win_T12"])

    def test_native_binaries_and_baseline(self):
        manifest = json.loads((A / "binary-manifest.json").read_text())
        for path, v in manifest["files"].items():
            self.assertEqual(sha(D / path), v["sha256"])
            self.assertEqual(sha(D / v["source"]), v["source_sha256"])
            self.assertTrue(v["build_byte_identical_same_source_path"])
        ref = json.loads((D / "qec64-k16-refine.json").read_text())
        self.assertEqual(ref["frozen_T12_exact_lower"], self.first["frozen_T12_exact_lower"])
        self.assertFalse(self.first["strict_win_T12"] or self.joint["strict_win_T12"])
