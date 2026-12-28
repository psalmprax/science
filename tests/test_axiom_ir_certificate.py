"""Independent verifier controls; no GTC/LOOP imports."""
import unittest
import hashlib
import json

from apedp_dyn.axiom_ir_certificate import verify_ff, verify_rev
from apedp_dyn.omega_field_isotopy_certificate import product


def ff(d, p):
    b = [1 << i for i in range(d)]
    T = [[product(x, y, p) for y in b] for x in b]
    terms = [[x, y, T[i][j]] for i, x in enumerate(b) for j, y in enumerate(b)]
    gates = [["CCX", i, d+j, 2*d+k] for i in range(d) for j in range(d)
             for k in range(d) if T[i][j] >> k & 1]
    return {"schema": "axiom.ff.mul-xor/v1", "field": {
        "degree": d, "polynomial": p, "left_to_poly": b,
        "right_to_poly": b, "poly_to_out": b}, "source_tensor": T,
        "source_tensor_sha256": hashlib.sha256(json.dumps(T, separators=(",", ":")).encode()).hexdigest(),
        "interface": {"inputs": ["left", "right", "target"], "outputs": ["left", "right", "target XOR product"],
                      "bank_width": d, "scratch": 0, "target_initial_state": "arbitrary"},
        "terms": terms, "gates": gates, "resources": {
        "width": 3*d, "scratch": 0, "ccx": len(gates), "cx": 0}}


class FieldTests(unittest.TestCase):
    def test_ff(self):
        for d,p in ((12,4179),(24,29681291)):
            with self.subTest(d=d):
                self.assertEqual(verify_ff(ff(d,p))["basis_pairs"], d*d)

    def test_interface(self):
        for key, value in (("inputs", ["target", "right", "left"]), ("outputs", []),
                           ("scratch", False), ("bank_width", 12.0),
                           ("target_initial_state", "zero"), ("extra", True)):
            bad = ff(12,4179)
            bad["interface"][key] = value
            with self.assertRaises(ValueError):
                verify_ff(bad)
        for key in ("interface", "source_tensor_sha256"):
            bad = ff(12,4179)
            del bad[key]
            with self.assertRaises(ValueError):
                verify_ff(bad)

    def test_ff_negative(self):
        for fault in ("basis", "type", "term", "target", "phase", "cost", "poly"):
            with self.subTest(fault=fault):
                c=ff(12,4179)
                if fault == "basis":
                    c["field"]["poly_to_out"][1] = 1
                elif fault == "type":
                    c["source_tensor"][0][0] = True
                elif fault == "term":
                    c["terms"][0][2] ^= 2
                elif fault == "target":
                    c["gates"].pop()
                    c["resources"]["ccx"] -= 1
                elif fault == "phase":
                    c["gates"].append(["CZ", 0, 1])
                elif fault == "cost":
                    c["resources"]["ccx"] -= 1
                elif fault == "poly":
                    c["field"]["polynomial"] = 4097
                with self.assertRaises(ValueError):
                    verify_ff(c)


def rev():
    return {"schema": "axiom.rev.region/v1", "interface_width": 3,
            "scratch_slots": 1, "reference": [["CCX", 0, 1, 2]],
            "gates": [["ALLOC_DIRTY", 3], ["CX", 3, 2],
                      ["CCX", 0, 1, 3], ["CX", 3, 2],
                      ["CCX", 0, 1, 3], ["RELEASE", 3],
                      ["ALLOC_CLEAN", 3], ["CX", 0, 3],
                      ["CX", 0, 3], ["RELEASE", 3]],
            "resources": {"width": 4, "scratch": 1,
                          "peak_live_scratch": 1, "ccx": 2, "cx": 4}}


class RevTests(unittest.TestCase):
    def test_rev(self):
        r=verify_rev(rev())
        self.assertEqual(r["resources"]["intervals"], [(3,0,5,"ALLOC_DIRTY"),(3,6,9,"ALLOC_CLEAN")])

    def test_rev_negative(self):
        for fault in ("dirty","clean","collision","phase","lifetime","false_peak","measurement","dirty_leak"):
            with self.subTest(fault=fault):
                c=rev()
                if fault == "dirty":
                    c["gates"].pop(4)
                elif fault == "clean":
                    c["gates"].pop(8)
                elif fault == "collision":
                    c["gates"].insert(1, ["ALLOC_CLEAN",3])
                elif fault == "phase":
                    c["gates"].insert(1, ["Z",3])
                elif fault == "lifetime":
                    c["gates"].insert(6, ["CX",3,2])
                elif fault == "false_peak":
                    c["resources"]["peak_live_scratch"] = 0
                elif fault == "measurement":
                    c["gates"].insert(1, ["HMR",3])
                else:
                    c["gates"].insert(1, ["CX",3,0])
                with self.assertRaises(ValueError):
                    verify_rev(c)


# Fixture-based integration controls are intentionally separate from proposer
# imports (pytest discovery and unittest discovery both find these).
class ReceiptTests(unittest.TestCase):
    def test_actual_proposer_receipts(self):
        from scripts.verify_axiom_ir_r1 import replay
        r=replay()
        self.assertEqual(r["ff"]["actual24"]["basis_pairs"],576)
        self.assertEqual(r["ff"]["actual24"]["resources"]["ccx"],99)
        self.assertEqual(r["scientia_alternate"]["resources"]["ccx"],42)
        self.assertEqual(r["scientia_alternate"]["resources"]["cx"],449)
        self.assertFalse(r["decoder_receipt_only"]["target_met"])
        self.assertEqual(r["loop"]["rev"][0]["states"],5)

    def test_receipt_mutations(self):
        import json
        from scripts.verify_axiom_ir_r1 import INPUT
        from apedp_dyn.axiom_ir_certificate import verify_phase,verify_loop_receipt
        for fault in ("field_digest","phase","phase_cost","DAG_dependency","false_infeasible"):
            with self.subTest(fault=fault):
                if fault=="field_digest":
                    x=json.loads((INPUT/"actual24-mul.json").read_text())
                    x["source_tensor_sha256"]="0"*64
                    fn=verify_ff
                elif fault in ("phase","phase_cost"):
                    x=json.loads((INPUT/"actual24-phase.json").read_text())
                    if fault=="phase":
                        x["gates"].append(["CZ",0,1])
                        x["resources"]["cz"]+=1
                    else:x["resources"]["cz"]-=1
                    fn=verify_phase
                else:
                    x=json.loads((INPUT/"axiom-ir-r1-local.json").read_text())
                    if fault=="DAG_dependency":
                        x["rev"][1]["plan"]["actions"][0]=["toggle",3]
                    else:x["rev"][0]["budget"]=3
                    fn=verify_loop_receipt
                with self.assertRaises(ValueError):
                    fn(x)

if __name__ == "__main__":
    unittest.main()
