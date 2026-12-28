"""Validate the frozen audit receipt without rerunning the expensive fit."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from apedp_dyn.calibration_challenge_audit import arm_state
from apedp_dyn.independent_parameter_audit import state

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "benchmarks/parameter_uncertainty_audit"


def test_frozen_plan_and_receipt_integrity():
    for line in (EVIDENCE / "R31_frozen.sha256").read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    raw = gzip.decompress((EVIDENCE / "R31_fresh_law_receipt.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == "f7e5cb5ab390d9f82714cabecda0886a48305730f22534af0d86c0e44fc4f2ee"
    result = json.loads(raw)
    plan = json.loads((EVIDENCE / "R31_fresh_law_plan.json").read_bytes())
    assert result["plan_sha256"] == hashlib.sha256((EVIDENCE / "R31_fresh_law_plan.json").read_bytes()).hexdigest()
    assert len(result["rows"]) == 32
    expected = {(i, label) for i, family in enumerate(plan["families"]) for label in family[2]}
    assert {(r["family"], r["label"]) for r in result["rows"]} == expected
    counts = Counter()
    controls = Counter()
    for row in result["rows"]:
        a, b = row["r29_receipt"], row["r30_receipt"]
        assert a["recorded_counted"] == b["recorded_counted"] == "unlabeled"
        assert row["R29"] == state(a, "wide_variable_projection", "covariance")
        assert row["R30"] == arm_state(b, "disagreement")
        assert row["R30_random"] == arm_state(b, "random")
        both = ("REJECTED" if "REJECTED" in (row["R29"], row["R30"]) else
                "REFUSED" if "REFUSED" in (row["R29"], row["R30"]) else "NOT_REJECTED")
        assert row["combined"] == both
        counts[row["label"], both] += 1
        panels = [p for p in a["panels"] if p.get("testable")]
        panels += [p for p in b["panels"] if p["status"] == "TESTED"]
        controls["panels"] += len(panels)
        controls["truth_rejected"] += sum(p["truth_control_rejected"] for p in panels)
        controls["offset_rejected"] += sum(p["offset_control_rejected"] for p in panels)
    assert counts == Counter({(r["label"], r["status"]): r["count"] for r in result["counts"]})
    assert dict(controls) == result["controls"]
