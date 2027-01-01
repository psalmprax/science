"""Independent, standard-library verification of NEXUS-QOS R8 arithmetic.

This does not reconstruct the physical graph or assume every supplied profile
covers it. The producer's full-graph replay and source identities establish
that separate premise. Here every supplied max-profile inequality, resource
census, and claimed rational bound is independently checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

S = 10**9


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decimal(value: Any) -> int:
    _check(isinstance(value, str) and value.isascii() and value.isdecimal(), "integer text")
    return int(value)


def verify_profile(quotient: Path, vector: Path, receipt: Path) -> dict[str, Any]:
    """Check all rows using an independent parser and exact Fraction arithmetic."""
    r = json.loads(receipt.read_text())
    v = json.loads(vector.read_text())
    _check(
        _sha(quotient) == r["quotient_sha256"] and _sha(vector) == r["vector_sha256"],
        "artifact identity",
    )
    scale = _decimal(v["scale"])
    values = [_decimal(x) for x in v["values"]]
    _check(scale > 0 and bool(values), "scale or empty vector")
    with quotient.open() as f:
        header = [int(x) for x in f.readline().split()]
        _check(len(header) == 9, "header")
        vertices, edges, projected, physical, shortest, norm, initial, classes, profiles = header
        d = r["distance"]
        _check(
            type(d) is int
            and d >= 3
            and d % 2 == 1
            and physical == 2 * d * d - 1
            and shortest >= d
            and 0 < norm < S
            and 0 < projected <= vertices
            and edges > 0
            and initial > 0
            and classes == len(values)
            and 0 < classes <= 2 * edges
            and profiles > 0,
            "model domain",
        )
        for key, actual in (
            ("vertices", vertices),
            ("edges", edges),
            ("projected_detectors", projected),
            ("physical_qubits", physical),
            ("shortest_path", shortest),
            ("row_norm", norm),
            ("initial_weight", initial),
            ("classes", classes),
            ("profiles", profiles),
        ):
            _check(r[key] == actual, "metadata mismatch: " + key)
        arc_count = profile_count = initial_sum = weighted = 0
        terminal_classes = 0
        for i in range(classes):
            row = [int(x) for x in f.readline().split()]
            _check(len(row) == 4, "class header")
            terminal, weight, count, m = row
            _check(terminal in (0, 1) and weight >= 0 and count > 0 and m > 0, "class domain")
            terminal_classes += terminal
            arc_count += count
            initial_sum += weight
            weighted += weight * values[i]
            profile_count += m
            seen: set[tuple[tuple[int, int], ...]] = set()
            for _ in range(m):
                terms = [int(x) for x in f.readline().split()]
                _check(
                    bool(terms) and terms[0] >= 0 and len(terms) == 1 + 2 * terms[0],
                    "profile format",
                )
                items = tuple(zip(terms[1::2], terms[2::2], strict=True))
                _check(
                    len({j for j, _ in items}) == len(items)
                    and items == tuple(sorted(items))
                    and items not in seen
                    and all(0 <= j < classes and 0 < w <= norm for j, w in items)
                    and sum(w for _, w in items) <= norm
                    and (not terminal or not items),
                    "profile domain",
                )
                seen.add(items)
                # Independent rational check; no invocation of discovery solver.
                lower = Fraction(terminal) + sum(
                    Fraction(w, S) * Fraction(values[j], scale) for j, w in items
                )
                _check(Fraction(values[i], scale) >= lower, "negative certificate slack")
        _check(
            not f.read().strip()
            and arc_count == 2 * edges
            and profile_count == profiles
            and initial_sum == initial
            and terminal_classes > 0,
            "coverage or census",
        )
    upper = min(Fraction(1), Fraction(weighted, S * scale))
    _check(
        upper == Fraction(r["per_memory_upper"])
        and min(1, 10**7 * upper) == Fraction(r["union_10M"]),
        "claimed bound mismatch",
    )
    return {
        "passed": True,
        "basis": r["basis"],
        "distance": d,
        "checked_profiles": profiles,
        "directed_arcs": arc_count,
        "per_memory_upper": str(upper),
        "quotient_sha256": _sha(quotient),
        "vector_sha256": _sha(vector),
        "scope": "supplied-profile arithmetic only; actual physical graph coverage separately required",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("quotient", type=Path)
    parser.add_argument("vector", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_profile(args.quotient, args.vector, args.receipt), indent=2))
