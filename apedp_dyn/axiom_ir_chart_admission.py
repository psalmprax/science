"""Exact chart cardinality and reversibility constraints, no compiler imports.

The chart normalizes a nonzero pair of h-bit half-words by exchanging halves
when the low half is zero. This verifier never assumes the legal decoder
domain equals all nonzero pairs, or that its surviving context carries no
information. Those are explicit interface conditions.
"""


from collections.abc import Hashable, Iterable
from typing import TypeAlias

_ContextKey: TypeAlias = tuple[int, int, Hashable]


def _require_hashable(*contexts: Hashable) -> None:
    # Exercise actual container-key semantics: a tuple containing an unhashable
    # object passes an isinstance(Hashable) check but is not a valid key.
    try:
        for context in contexts:
            _ = {context}
    except TypeError as exc:
        raise ValueError("context must be immutable") from exc


def chart(x: int, y: int, h: int = 12) -> tuple[int, int, int]:
    if type(h) is not int or not 1 <= h <= 24:
        raise ValueError("half width")
    q = 1 << h
    if any(type(v) is not int or not 0 <= v < q for v in (x, y)) or not (x or y):
        raise ValueError("nonzero carry required")
    return (x, y, 0) if x else (y, x, 1)


def inverse(u: int, v: int, g: int, h: int = 12) -> tuple[int, int]:
    q = 1 << h
    if (
        any(type(t) is not int for t in (u, v, g))
        or not 0 < u < q
        or not 0 <= v < q
        or g not in (0, 1)
    ):
        raise ValueError("chart coordinate bounds")
    if g and v:
        raise ValueError("tagged image condition")
    return (v, u) if g else (u, v)


def cardinality_bound(h: int = 12) -> dict[str, str | int | bool]:
    """Minimum retained state for *all* nonzero pairs, normalized low half."""
    if type(h) is not int or not 1 <= h <= 24:
        raise ValueError("half width")
    q = 1 << h
    domain = q * q - 1
    codomain = (q - 1) * q
    # q-1 two-element fibers (both input orientations), remaining singletons.
    collisions = q - 1
    single = (q - 1) * (q - 1)
    if single + 2 * collisions != domain or single + collisions != codomain:
        raise ArithmeticError("fiber cardinality identity")
    return {
        "scope": "arbitrary nonzero input pairs, normalized nonzero low half, no other distinguishing context",
        "half_bits": h,
        "domain_size": domain,
        "codomain_size": codomain,
        "deficit": domain - codomain,
        "two_element_fibers": collisions,
        "singleton_fibers": single,
        "minimum_extra_bits": 1,
        "minimum_excluded_inputs_without_context": domain - codomain,
        "gauge_free_injective_same_width_possible": False,
    }


def verify_fixed_chart_context(
    rows: Iterable[_ContextKey], *, h: int = 12
) -> dict[str, object]:
    """Finite exact collision screen: known input pair and *retained* context.

    Each row is (x,y,context). Context must be immutable/hashable, explicitly
    supplied and preserved by the candidate, not an ephemeral scratch or
    unverified claim. Report witnesses within the enumerated panel only.
    """
    seen: dict[_ContextKey, _ContextKey] = {}
    inputs: set[_ContextKey] = set()
    collisions: list[tuple[_ContextKey, _ContextKey, _ContextKey]] = []
    for x, y, c in rows:
        _require_hashable(c)
        inp = x, y, c
        if inp in inputs:
            raise ValueError("duplicate input")
        inputs.add(inp)
        u, v, _g = chart(x, y, h)
        out = u, v, c
        if out in seen:
            collisions.append((seen[out], inp, out))
        else:
            seen[out] = inp
    return {
        "status": "COLLISION" if collisions else "INJECTIVE_ON_ENUMERATED_PANEL_ONLY",
        "inputs": len(inputs),
        "distinct_outputs": len(seen),
        "collisions": collisions,
        "legal_domain_complete": False,
    }


def hmr_drop_counterexample(x: int, h: int = 12) -> dict[str, object]:
    """Exact branchwise obstruction: HMR on tag cannot resolve ambiguity.

    The two basis states have identical normalized pair and opposite chart
    tag. For either fixed X-measurement outcome b, post-reset outputs are
    the same basis vector with signs 1 and (-1)^b; both amplitudes have
    equal nonzero norm 1/sqrt(2). The normalized 1x2 branch matrix has
    rank 1, so no recovery using that output and outcome can invert both.
    """
    left_chart = chart(x, 0, h)
    r = chart(0, x, h)
    if left_chart[:2] != r[:2] or left_chart[2] == r[2]:
        raise ArithmeticError("not a two-element fiber")
    return {
        "inputs": [[x, 0], [0, x]],
        "normalized": list(left_chart[:2]),
        "branch_coefficients": [[1, 1], [1, -1]],
        "common_amplitude_denominator": "sqrt(2)",
        "rank_each_branch": 1,
        "rank_required": 2,
        "reversible_with_only_normalized_pair_and_classical_HMR_outcome": False,
    }


def verify_gauge_free_panel(
    rows: Iterable[tuple[int, int, Hashable, int, int, Hashable]], *, h: int = 12
) -> dict[str, object]:
    """Falsify arbitrary candidate encoding on explicit basis panels.

    Each row is (input_low,input_high,retained_context,encoded_low,
    encoded_high,output_context). This does not certify gate phase or legal
    domain completeness. The caller must provide/pin the full admissible
    domain and actual circuit-context restoration separately.
    """
    if type(h) is not int or not 1 <= h <= 24:
        raise ValueError("half width")
    q = 1 << h
    seen: dict[_ContextKey, _ContextKey] = {}
    inp: set[_ContextKey] = set()
    bad: list[dict[str, object]] = []
    for x, y, c, u, v, cv in rows:
        chart(x, y, h)  # strict input bounds
        _require_hashable(c, cv)
        i = x, y, c
        if i in inp:
            raise ValueError("duplicate input")
        inp.add(i)
        if c != cv or type(u) is not int or type(v) is not int or not 0 < u < q or not 0 <= v < q:
            bad.append({"status": "ENCODING_CONTRACT_VIOLATION", "input": i})
            continue
        out = u, v, cv
        if out in seen:
            bad.append({"status": "COLLISION", "inputs": [seen[out], i], "encoded": out})
        else:
            seen[out] = i
    return {
        "status": "FALSIFIED" if bad else "INJECTIVE_ON_ENUMERATED_PANEL_ONLY",
        "inputs": len(inp),
        "distinct_valid_encodings": len(seen),
        "counterexamples": bad,
        "legal_domain_complete": False,
        "phase_certified": False,
    }
