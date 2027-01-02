"""Exact local proof checker for virtual circuit rewrites; no proposer imports.

Every nontrivial local equivalence/commutation is checked by the independent
dense cyclotomic unitary oracle over every local computational basis vector.
The output permutation is explicitly replayed. Full circuits need not be
expanded to prove these bounded local identities.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from functools import lru_cache
from typing import TypeAlias, TypedDict, cast

from .vqc_exact_oracle import DenseExact, Gate, check_gate

CanonicalGate: TypeAlias = tuple[str | int, ...]


class RewriteStep(TypedDict):
    kind: str
    indices: list[int]
    replacement: Sequence[Gate]


class RewriteReceipt(TypedDict):
    schema: str
    n: int
    source: Sequence[Gate]
    mapped: Sequence[Gate]
    output_permutation: list[int]
    steps: list[RewriteStep]
    selected: Sequence[Gate]
    source_id: str
    candidate_id: str
    truncated: bool


class Component(TypedDict):
    wires: Sequence[int]
    gates: Sequence[Gate]


def digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def canonical(n: int, g: Gate) -> CanonicalGate:
    op, w, _k = check_gate(n, g)
    if op in ("P8", "CNOT"):
        raise ValueError("use canonical primitive gates")
    if op in ("CZ", "CCZ", "SWAP"):
        w = tuple(sorted(w))
    if op == "CCX":
        w = (*tuple(sorted(w[:-1])), w[-1])
    return (op, *w)


@lru_cache(maxsize=16384)
def _exact_equivalent(n: int, left: tuple[CanonicalGate, ...], right: tuple[CanonicalGate, ...]) -> bool:
    if n > 6:
        raise ValueError("local support bound")
    for x in range(1 << n):
        left_state = DenseExact(n, x).run(left)
        r = DenseExact(n, x).run(right)
        if left_state.v != r.v:
            return False
    return True


def local_equivalent(a: Sequence[CanonicalGate], b: Sequence[CanonicalGate]) -> bool:
    # Normalize arbitrary wire names into a deterministic dense local support.
    wires = sorted({q for g in (*a, *b) for q in cast(tuple[int, ...], g[1:])})
    if len(wires) > 6:
        raise ValueError("local support")
    remap = {q: i for i, q in enumerate(wires)}

    def norm(gates: Sequence[CanonicalGate]) -> tuple[CanonicalGate, ...]:
        return tuple((g[0], *(remap[q] for q in cast(tuple[int, ...], g[1:]))) for g in gates)

    return _exact_equivalent(len(wires), norm(a), norm(b))


def verify_rewrite(receipt: RewriteReceipt) -> dict[str, object]:
    if (
        set(receipt)
        != {
            "schema",
            "n",
            "source",
            "mapped",
            "output_permutation",
            "steps",
            "selected",
            "source_id",
            "candidate_id",
            "truncated",
        }
        or receipt["schema"] != "axiom.virtual-rewrite/v1"
    ):
        raise ValueError("rewrite schema")
    n = receipt["n"]
    if type(n) is not int or not 1 <= n <= 256:
        raise ValueError("width")
    source = [canonical(n, g) for g in receipt["source"]]
    if (
        any(tuple(a) != b for a, b in zip(receipt["source"], source, strict=False))
        or digest(source) != receipt["source_id"]
    ):
        raise ValueError("source canonical digest")
    if len(source) > 20000 or len(receipt["steps"]) > 50000:
        raise ValueError("receipt cap")
    perm = list(range(n))
    mapped = []
    for gate in source:
        op, w = gate[0], cast(tuple[int, ...], gate[1:])
        if op == "SWAP":
            a, b = w
            perm[a], perm[b] = perm[b], perm[a]
        else:
            mapped.append(canonical(n, (op, *(perm[q] for q in w))))
    if mapped != [tuple(g) for g in receipt["mapped"]] or perm != receipt["output_permutation"]:
        raise ValueError("SWAP frame mapping")
    cur = list(mapped)
    counts = {"cancel": 0, "phase": 0, "color": 0}
    commute_pairs = 0
    for step in receipt["steps"]:
        if set(step) != {"kind", "indices", "replacement"} or step["kind"] not in counts:
            raise ValueError("rewrite step schema")
        kind = step["kind"]
        idx = step["indices"]
        if (
            not isinstance(idx, list)
            or any(type(i) is not int for i in idx)
            or not idx
            or len(set(idx)) != len(idx)
            or sorted(idx) != idx
            or not 0 <= idx[0] <= idx[-1] < len(cur)
        ):
            raise ValueError("step index")
        repl = [canonical(n, g) for g in step["replacement"]]
        if repl != [tuple(g) for g in step["replacement"]]:
            raise ValueError("replacement canonical")
        if kind == "color":
            if len(idx) != 3 or idx != list(range(idx[0], idx[0] + 3)) or len(repl) != 1:
                raise ValueError("color arity")
            a, b = idx[0], idx[-1]
            if not local_equivalent(cur[a : b + 1], repl):
                raise ValueError("color unitary mismatch")
            cur[a : b + 1] = repl
        else:
            if len(idx) != 2 or (kind == "cancel" and repl) or (kind == "phase" and len(repl) > 1):
                raise ValueError("pair rewrite arity")
            a, b = idx
            h, g = cur[a], cur[b]
            for between in cur[a + 1 : b]:
                if not set(between[1:]) & set(g[1:]):
                    commute_pairs += 1
                    continue
                if not local_equivalent([between, g], [g, between]):
                    raise ValueError("noncommuting move")
                commute_pairs += 1
            if not local_equivalent([h, g], repl):
                raise ValueError("replacement unitary mismatch")
            cur[a : b + 1] = repl + cur[a + 1 : b]
        counts[kind] += 1
    selected = [tuple(g) for g in receipt["selected"]]
    if selected != cur or digest([cur, perm]) != receipt["candidate_id"]:
        raise ValueError("final candidate digest")
    return {
        "status": "EXACT_LOCAL_REWRITE_AND_OUTPUT_PERMUTATION",
        "n": n,
        "source_gates": len(source),
        "selected_gates": len(cur),
        "rewrite_counts": counts,
        "commutations_checked": commute_pairs,
        "source_id": receipt["source_id"],
        "candidate_id": receipt["candidate_id"],
        "output_permutation": perm,
        "phase_preserved_exactly": True,
        "global_width_claimed": False,
    }


def verify_components(
    n: int, gates: Sequence[Gate], components: Sequence[Component | Sequence[int]]
) -> dict[str, object]:
    """Prove disjoint tensor-product partition exactly, no hidden cross gates."""
    if type(n) is not int or not 1 <= n <= 256:
        raise ValueError("width")
    wire_to_comp = {}
    rows: list[list[CanonicalGate]] = []
    local_indices = []
    for i, c in enumerate(components):
        if isinstance(c, dict):
            if set(c) != {"wires", "gates"}:
                raise ValueError("component schema")
            wires = c["wires"]
        else:
            wires = c
        if not wires:
            raise ValueError("empty component")
        local_indices.append({q: j for j, q in enumerate(wires)})
        rows.append([])
        for q in wires:
            if type(q) is not int or not 0 <= q < n or q in wire_to_comp:
                raise ValueError("component wire")
            wire_to_comp[q] = i
    if len(wire_to_comp) != n:
        raise ValueError("missing component wire")
    for g in gates:
        op, w, _k = check_gate(n, g)
        ids = {wire_to_comp[q] for q in w}
        if len(ids) != 1:
            raise ValueError("cross-component interaction")
        i = next(iter(ids))
        idx = local_indices[i]
        rows[i].append(canonical(len(idx), (op, *(idx[q] for q in w))))
    for c, actual in zip(components, rows, strict=False):
        if isinstance(c, dict):
            nlocal = len(c["wires"])
            supplied = [canonical(nlocal, g) for g in c["gates"]]
            if supplied != actual or supplied != [tuple(g) for g in c["gates"]]:
                raise ValueError("component local gate projection/order")
    return {
        "status": "EXACT_DISJOINT_COMPONENT_PARTITION",
        "width": n,
        "components": len(components),
        "component_gate_counts": [len(r) for r in rows],
        "local_projection_checked": all(isinstance(c, dict) for c in components),
    }
