"""ArtCog-inspired claim fidelity sidecar (audit-only; no proof verdict).

Schema fixture-claim-v1 is a restricted first-order representation. Both
records have a claim_id, distinct role, source_revision, origin fixture,
typed prefix binders, ordered assumptions, and conclusion. Prefix binder
names alone are alpha-normalized. Terms are explicit bound/free/nat nodes;
formulas are eq/le/lt/implies. Types other than Nat are outside this first
fragment. No arbitrary Lean text, macros, or coercions are parsed. A future
live study requires independently reviewed reference records and pinned,
trusted Lean elaboration exports; metadata supplied by a caller does not
establish that trust. The fixture comparator never grants a proof verdict.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import re
import sys

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*\Z")
_REV = re.compile(r"[0-9a-f]{40}\Z")
_KEYS = {
    "schema",
    "origin",
    "role",
    "claim_id",
    "source_revision",
    "binders",
    "assumptions",
    "conclusion",
}


class Unsupported(ValueError):
    pass


def _name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value.strip()):
        raise Unsupported("unsupported identifier")
    return value.strip()


def _normalize(record, role):
    if not isinstance(record, dict) or set(record) != _KEYS:
        raise Unsupported("missing or unknown record field")
    if record["schema"] != "fixture-claim-v1" or record["origin"] != "fixture":
        raise Unsupported("live Lean export not authenticated")
    if record["role"] != role:
        raise Unsupported("wrong record role")
    if not isinstance(record["source_revision"], str) or not _REV.fullmatch(
        record["source_revision"]
    ):
        raise Unsupported("missing pinned source revision")
    if type(record["binders"]) is not list or type(record["assumptions"]) is not list:
        raise Unsupported("invalid sequence")
    positions = {}
    binders = []
    for index, binder in enumerate(record["binders"]):
        if not isinstance(binder, dict) or set(binder) != {"name", "type", "quantifier"}:
            raise Unsupported("invalid binder")
        name, typ, quant = _name(binder["name"]), _name(binder["type"]), _name(binder["quantifier"])
        if typ != "Nat" or quant not in ("forall", "exists") or name in positions:
            raise Unsupported("unsupported binder or domain")
        positions[name] = index
        binders.append((quant, typ))

    def term(node):
        if not isinstance(node, dict):
            raise Unsupported("invalid term")
        kind = node.get("kind")
        if kind == "nat" and set(node) == {"kind", "value"}:
            value = node["value"]
            if type(value) is not int or value < 0:
                raise Unsupported("invalid natural literal")
            return ("nat", value)
        if kind == "bound" and set(node) == {"kind", "name"}:
            name = _name(node["name"])
            if name not in positions:
                raise Unsupported("unbound variable")
            return ("bound", positions[name])
        if kind == "free" and set(node) == {"kind", "name", "type"}:
            name, typ = _name(node["name"]), _name(node["type"])
            if typ != "Nat" or name in positions:
                raise Unsupported("ambiguous free symbol or domain")
            return ("free", name, typ)
        raise Unsupported("unsupported term")

    def formula(node, depth=0):
        if depth > 64 or not isinstance(node, dict):
            raise Unsupported("unsupported formula depth or shape")
        if set(node) != {"op", "left", "right"}:
            raise Unsupported("unsupported formula")
        op = _name(node["op"])
        if op in ("eq", "le", "lt"):
            return (op, term(node["left"]), term(node["right"]))
        if op == "implies":
            return (op, formula(node["left"], depth + 1), formula(node["right"], depth + 1))
        raise Unsupported("unsupported connective")

    return {
        "claim_id": _name(record["claim_id"]),
        "binders": tuple(binders),
        "assumptions": tuple(formula(a) for a in record["assumptions"]),
        "conclusion": formula(record["conclusion"]),
    }


def compare_claim(reference, candidate):
    """Compare fixture structure only; report the first divergent field."""
    try:
        ref = _normalize(reference, "reference")
        cand = _normalize(candidate, "candidate")
    except (Unsupported, TypeError, RecursionError) as exc:
        return {
            "verdict": "review_required",
            "field": None,
            "reason": str(exc),
            "mode": "fixture",
            "proof_verdict": None,
        }
    for key in ("claim_id", "binders", "assumptions", "conclusion"):
        if ref[key] != cand[key]:
            return {
                "verdict": "changed_statement",
                "field": key,
                "reason": None,
                "mode": "fixture",
                "proof_verdict": None,
            }
    return {
        "verdict": "matching_structure",
        "field": None,
        "reason": None,
        "mode": "fixture",
        "proof_verdict": None,
    }


def _fixtures():
    def b(name):
        return {"kind": "bound", "name": name}

    def n(value):
        return {"kind": "nat", "value": value}

    def f(op, left, right):
        return {"op": op, "left": left, "right": right}

    def binder(name, q):
        return {"name": name, "type": "Nat", "quantifier": q}

    r = dict(
        schema="fixture-claim-v1",
        origin="fixture",
        role="reference",
        claim_id="example",
        source_revision="a" * 40,
        binders=[binder("x", "forall"), binder("y", "exists")],
        assumptions=[f("lt", b("x"), b("y"))],
        conclusion=f("implies", f("le", b("x"), b("y")), f("lt", b("x"), n(7))),
    )
    # Separately constructed candidate (not a copy of the reference).
    c = dict(
        schema="fixture-claim-v1",
        origin="fixture",
        role="candidate",
        claim_id=" example ",
        source_revision="b" * 40,
        binders=[binder("u", "forall"), binder("v", "exists")],
        assumptions=[f("lt", b("u"), b("v"))],
        conclusion=f("implies", f("le", b("u"), b("v")), f("lt", b("u"), n(7))),
    )
    yield "alpha_whitespace", r, c, "matching_structure"
    mutations = [
        ("quantifier_order", lambda x: x["binders"].reverse(), "changed_statement"),
        (
            "added_premise",
            lambda x: x["assumptions"].append(f("eq", b("u"), n(0))),
            "changed_statement",
        ),
        ("removed_premise", lambda x: x["assumptions"].clear(), "changed_statement"),
        (
            "changed_constant",
            lambda x: x["conclusion"]["right"]["right"].update(value=8),
            "changed_statement",
        ),
        (
            "changed_inequality",
            lambda x: x["conclusion"]["right"].update(op="le"),
            "changed_statement",
        ),
        ("changed_domain", lambda x: x["binders"][0].update(type="Int"), "review_required"),
        (
            "coercion",
            lambda x: x["conclusion"]["right"]["right"].update(kind="cast"),
            "review_required",
        ),
        ("macro", lambda x: x["conclusion"].update(op="opaque"), "review_required"),
        ("no_provenance", lambda x: x.update(source_revision=""), "review_required"),
        ("same_role", lambda x: x.update(role="reference"), "review_required"),
        ("live_claim", lambda x: x.update(origin="Lean"), "review_required"),
    ]
    for name, mutate, verdict in mutations:
        mutated = copy.deepcopy(c)
        mutate(mutated)
        yield name, r, mutated, verdict
    swapped = copy.deepcopy(c)
    q = swapped["conclusion"]
    q["left"], q["right"] = q["right"], q["left"]
    yield "reversed_implication", r, swapped, "changed_statement"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--study", action="store_true")
    args = parser.parse_args(argv)
    if args.study:
        print(
            json.dumps(
                {
                    "mode": "study",
                    "verdict": "blocked",
                    "reason": "No authenticated pinned Lean export and independently reviewed reference adapter; no live comparison performed",
                    "python": platform.python_version(),
                    "cases": [],
                }
            )
        )
        return 2
    cases = [
        {"id": name, "expected": expected, "actual": compare_claim(r, c)["verdict"]}
        for name, r, c, expected in _fixtures()
    ]
    ok = all(row["expected"] == row["actual"] for row in cases)
    print(
        json.dumps({"mode": "fixture", "checks_passed": ok, "cases": cases, "proof_verdict": None})
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
