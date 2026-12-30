"""Pinned Lean source statement audit, independent of fixture-claim-v1.

This is deliberately lexical: it checks reviewed statement text and source hashes,
not elaborated ASTs or theorem validity. Drift always requires review.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

REVISION = "d8ac98baa1243d2136beac15511a3f0af7a6f871"
PINS = {
    "Promotion.lean": "60a1f10c0c135fd6e5c47522ba278413a8a946693653c3186146cba94c248d62",
    "Holdout.lean": "1b4e44362f43fa9e575ca72c47cc025df1eb32a8f9cee6a816e031447e02dd2e",
    "Dimensions.lean": "8fa93c8bfbe266916ce5752711829388c7af5d4abe531151d61d5aa30cf2d525",
}
TOOLCHAIN = "42779d67b81608af8a12aa4328d2ab47ca201925b3b2bd68369587b5340bb434"
# Explicit review references; not dynamically copied from the candidate declarations.
EXPECTED = {
    "Promotion.lean": {
        "halted_is_terminal": "(t : Tracker) (h : t.halted = true) (stage : Nat) (ok : Bool) : step t stage ok = none",
        "only_the_next_stage": "(t t' : Tracker) (stage : Nat) (ok : Bool) (h : step t stage ok = some t') : stage = t.highest + 1",
        "failure_halts": "(t t' : Tracker) (stage : Nat) (h : step t stage false = some t') : t'.halted = true ∧ t'.highest = t.highest",
        "step_bounds": "(t t' : Tracker) (stage : Nat) (ok : Bool) (h : step t stage ok = some t') : t.highest ≤ t'.highest ∧ t'.highest ≤ t.highest + 1",
    },
    "Holdout.lean": {
        "burned_refuses_everyone": "(budget : Nat) (s : Slice) (c : Nat) (h : s.burned = true) : claim budget s c = none",
        "nothing_after_a_burn": "(budget : Nat) (s : Slice) (c : Nat) : claim budget (burn s) c = none",
        "budget_is_respected": "(budget : Nat) (s s' : Slice) (c : Nat) (within : s.inspectors.length ≤ budget) (h : claim budget s c = some s') : s'.inspectors.length ≤ budget",
        "newcomer_refused_when_spent": "(budget : Nat) (s : Slice) (c : Nat) (spent : budget ≤ s.inspectors.length) (new : c ∉ s.inspectors) : claim budget s c = none",
    },
    "Dimensions.lean": {
        "mul_comm": "(a b : Dim) : a * b = b * a",
        "mul_assoc": "(a b c : Dim) : a * b * c = a * (b * c)",
        "kinetic_energy_consistent": ": mass * velocity ^ (2 : Int) = energy",
        "newtonian_gravity_consistent": ": gravitationalConstant * mass * mass / length ^ (2 : Int) = force",
        "momentum_is_not_energy": ": mass * velocity ≠ energy",
        "monomial_scale": "(c x k : Nat) : (c * x) ^ k = c ^ k * x ^ k",
        "bivariate_monomial_scale": "(c x y a b : Nat) : (c * x) ^ a * (c * y) ^ b = c ^ (a + b) * (x ^ a * y ^ b)",
    },
}


def _normalize(s):
    return " ".join(s.split())


def _digest(b):
    return hashlib.sha256(b).hexdigest()


def audit(root):
    root = Path(root)
    results = []
    files = []
    for filename, claims in EXPECTED.items():
        path = root / "ApedpChecked" / filename
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8")
            matched = _digest(raw) == PINS[filename]
        except (OSError, UnicodeError):
            raw = b""
            text = ""
            matched = False
        files.append({"file": filename, "sha256": _digest(raw), "pinned": matched})
        for name, expected in claims.items():
            # Restricted existing declaration form. On any source drift this is
            # diagnostic only, never a trusted match or an elaboration result.
            candidates = re.findall(
                r"^theorem\s+" + re.escape(name) + r"(?=\s|:)\s*(.*?)\s*:=", text, re.M | re.S
            )
            status = (
                "matching_text"
                if len(candidates) == 1 and _normalize(candidates[0]) == _normalize(expected)
                else "changed_or_missing"
            )
            results.append(
                {
                    "file": filename,
                    "claim": name,
                    "statement_status": status,
                    "source_pinned": matched,
                }
            )
    try:
        toolchain_pinned = _digest((root / "lean-toolchain").read_bytes()) == TOOLCHAIN
    except OSError:
        toolchain_pinned = False
    passed = (
        toolchain_pinned
        and all(x["pinned"] for x in files)
        and all(x["statement_status"] == "matching_text" for x in results)
    )
    return {
        "mode": "pinned_lean_source_audit",
        "reference_revision": REVISION,
        "files": files,
        "claims": results,
        "toolchain_pinned": toolchain_pinned,
        "verdict": "source_text_matches" if passed else "review_required",
        "proof_verdict": None,
        "elaborated_export_verified": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="lean_checked")
    a = p.parse_args()
    r = audit(a.root)
    print(json.dumps(r, sort_keys=True))
    raise SystemExit(0 if r["verdict"] == "source_text_matches" else 2)
