"""Opt-in replay for the frozen QEC extraction reference; no runtime promotion."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MANIFEST = "qec-extraction-benchmark-v1.json"
MANIFEST_SHA256 = "c2323656d28516258de70fd4ce333f62ee65e1564ce13c1b2a25a483698eb05f"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_identity(root: Path = HERE) -> dict[str, Any]:
    """Fail before importing any scientific implementation if evidence drifted."""
    root = root.resolve()
    require(digest(root / MANIFEST) == MANIFEST_SHA256, "manifest hash mismatch")
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = root / name
        require(path.resolve().parent == root, f"invalid evidence path: {name}")
        require(digest(path) == expected, f"evidence hash mismatch: {name}")
    return manifest


def assert_arm_receipt(arm: dict[str, Any], result: dict[str, Any]) -> None:
    """Compare every recomputed integer count and bound to the pinned receipt."""
    expected = arm["expected"]
    require(result == expected, "recomputed exact receipt differs from frozen arm")


def compare(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """The one-circuit joint-improvement certificate for the fixed 1e-5 channel."""
    improvements = {}
    for idx, label in ((2, "observed_only"), (3, "perfect_terminal")):
        old, new = reference["bounds"][idx], candidate["bounds"][idx]
        require(
            old["p_location"] == new["p_location"] == 1e-5
            and old["observed_with_perfect_terminal_syndrome"]
            == new["observed_with_perfect_terminal_syndrome"]
            == (idx == 3),
            f"channel mismatch: {label}",
        )
        require(new["failure_upper"] < old["failure_lower"], f"overlap or regression: {label}")
        improvements[label] = 100 * (1 - new["failure_upper"] / old["failure_lower"])
    return improvements


def replay() -> dict[str, Any]:
    # The original independent checkers use assert internally; never run with -O.
    require(__debug__, "Python assertions must remain enabled")
    manifest = verify_identity()
    from elementary_temporal import (
        combine,
        elementary_locations,
        encode_round,
        exact,
        verify_forward,
    )
    from grassl_verify import verify_structure
    from signed_schedule import verify

    original = json.loads((HERE / "higher-order-independent.json").read_text())
    baseline_receipt = json.loads((HERE / "elementary-temporal.json").read_text())["higher_order"]
    redesigned = json.loads((HERE / "minimum-y-basis-degree7.json").read_text())["higher_order"]
    source_arms = {
        "baseline": (original["basis"], original["fault_portfolio"], baseline_receipt["baseline"]),
        "candidate": (
            redesigned["basis"],
            redesigned["portfolio"],
            next(
                row
                for row in redesigned["study"]["exact_finalists"]
                if row["seeds"] == manifest["arms"]["candidate"]["seeds"]
            ),
        ),
    }
    geometry = manifest["geometry"]
    outputs = {}
    subgroups = {}
    for label, arm in manifest["arms"].items():
        rows, portfolio, receipt = source_arms[label]
        lookup = {row["seed"]: row["schedule"] for row in portfolio["all"]}
        require(rows == arm["basis"], f"basis mismatch: {label}")
        require(receipt == arm["expected"], f"source receipt mismatch: {label}")
        require(receipt["seeds"] == arm["seeds"], f"seed mismatch: {label}")
        require(
            [lookup[seed] for seed in arm["seeds"]] == arm["schedules"],
            f"schedule mismatch: {label}",
        )
        require(len(rows) == geometry["generator_rank"], f"generator count mismatch: {label}")
        subgroup = verify_structure(rows)
        require(len(subgroup) == geometry["subgroup_order"], f"subgroup order mismatch: {label}")
        subgroups[label] = subgroup
        encoded = []
        proofs = []
        for r, schedule in enumerate(arm["schedules"]):
            proof = verify(rows, schedule, [])
            require(proof["checked_signed_pauli_generators"] == 54, "incomplete signed tableau")
            require(
                proof["exact_ideal_clifford_equivalent_up_to_global_phase"],
                "signed equivalence failed",
            )
            require(
                proof["check_data_interactions"] == geometry["entangling_interactions_per_round"],
                "interaction count",
            )
            require(proof["interaction_layers"] == geometry["interaction_layers"], "layer count")
            require(
                proof["ancilla_correction_cz"] == geometry["ancilla_correction_cz"],
                "correction count",
            )
            require(
                proof["scheduled_elementary_gate_count"] == arm["elementary_gates_per_round"],
                "elementary count",
            )
            forward = verify_forward(rows, schedule)
            require(forward["all_masks_match"], "independent forward fault propagation failed")
            proofs.append({"signed": proof, "forward": forward})
            encoded.append(encode_round(rows, elementary_locations(rows, schedule), r))
        require(len(encoded) == geometry["rounds"], "round count")
        events, types = combine(*encoded)
        result = exact(events, types)
        result["seeds"] = arm["seeds"]
        assert_arm_receipt(arm, result)
        require(
            result["first_order_terminal"]["weighted_failures"] == 0,
            "nonzero first-order terminal ambiguity",
        )
        outputs[label] = {
            "result": result,
            "proofs": proofs,
            "elementary_gates_per_round": arm["elementary_gates_per_round"],
        }
    require(subgroups["baseline"] == subgroups["candidate"], "stabilizer subgroup changed")
    old, new = outputs["baseline"], outputs["candidate"]
    require(
        new["elementary_gates_per_round"] <= old["elementary_gates_per_round"],
        "elementary gate regression",
    )
    require(new["result"]["locations"] <= old["result"]["locations"], "location regression")
    improvements = compare(old["result"], new["result"])
    return {
        "status": "FROZEN_RESEARCH_REFERENCE_REPLAYED",
        "source_commit": manifest["source_commit"],
        "manifest_sha256": MANIFEST_SHA256,
        "arms": outputs,
        "conservative_improvement_percent": improvements,
        "scope": manifest["model"]["limits"],
    }


if __name__ == "__main__":
    try:
        print(json.dumps(replay(), sort_keys=True))
    except (ValueError, AssertionError, OSError, KeyError) as exc:
        print(f"QEC benchmark REJECTED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
