"""Independent check of LOOP's gauge-free bounded diagonal consumer.
Exact small field full state/phase, and 48-wire shared dirty macro ANF.
The actual outer/finish degree and disjoint-word/source alias contract is unproven.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from apedp_dyn.omega_qdc_virtual import V, simulate


def field_mul(a, b, m, mod):
    z = 0
    while b:
        if b & 1:
            z ^= a
        a <<= 1
        if a & (1 << m):
            a ^= mod
        b >>= 1
    return z


def expected(state, m, mod, mask, degree):
    a, b, d, k = [state >> (i * m) & ((1 << m) - 1) for i in range(4)]
    if d:
        return 0
    if degree:
        scale = a or b
        if degree == 2:
            scale = field_mul(scale, scale, m, mod)
        k = field_mul(scale, k, m, mod)
    return (k & mask).bit_count() & 1


def evaluate(gates, states, n):
    x = np.array(states, dtype=np.uint64)
    out = x.copy()
    sign = np.zeros(len(x), dtype=np.uint8)
    for op, qs, b, c in gates:
        if b is not None or c is not None or op not in (16, 17, 32, 33, 48, 49):
            raise ValueError("gate")
        if any(not 0 <= q < n for q in qs):
            raise ValueError("wire")
        cond = np.ones(len(x), dtype=np.uint8)
        for q in qs[:-1] if op & 1 else qs:
            cond &= ((out >> q) & 1).astype(np.uint8)
        if op & 1:
            out ^= cond.astype(np.uint64) << qs[-1]
        else:
            sign ^= cond
    if np.any(out != x):
        raise ValueError("dirty restoration")
    return sign


def run(receipt):
    from axiom_loop.ir.ff import Field
    from axiom_loop.ir.projective_phase import emit_echo_factored, guarded_echo

    r = json.loads(Path(receipt).read_text())
    small = []
    large = []
    full12 = []
    f = Field(3, 11)
    states = list(range(1 << 12))
    for degree in (0, 1, 2):
        for mask in range(1, 8):
            gates = emit_echo_factored(f, mask, degree)
            a = evaluate(gates, states, 12)
            b = np.array([expected(s, 3, 11, mask, degree) for s in states], dtype=np.uint8)
            if np.any(a != b):
                raise ValueError("full GF8 phase")
            v, p = simulate(gates, {})
            if any(v.get(q, V(q)) != V(q) for q in range(12)):
                raise ValueError("symbolic state")
            v2 = a.copy()
            if degree == 1 and mask == 1:
                try:
                    v2 = evaluate(gates[:-1], states, 12)
                    ok = not np.array_equal(v2, b)
                except ValueError:
                    ok = True
                if not ok:
                    raise ValueError("omitted gate accepted")
            row = next(
                x
                for x in r["rows"]
                if x["field"] == [3, 11] and x["degree"] == degree and x["mask"] == mask
            )
            if len(gates) != row["echo_gate_count"] or len(p) != row["echo"]["phase_terms"]:
                raise ValueError("receipt cost")
            small.append(
                {
                    "degree": degree,
                    "mask": mask,
                    "gate_count": len(gates),
                    "basis_assignments": len(states),
                    "ANF_terms": len(p),
                }
            )
    root = tuple(range(24, 36))
    low = tuple(range(12))
    for guard, terms, dirty in [
        (root, [(36,)], 0),
        (root, [(i, 36 + i) for i in range(12)], 12),
        (root + low, [(12 + i, 36 + i) for i in range(11)], 23),
        (root + low, [(23, 47)], 12),
    ]:
        g = guarded_echo(48, guard, terms, dirty)
        v, p = simulate(g, {})
        expected_poly = {sum(1 << q for q in guard + t) for t in terms}
        if p != expected_poly or any(v.get(q, V(q)) != V(q) for q in range(48)):
            raise ValueError("shared dirty macro")
        large.append(
            {
                "guards": len(guard),
                "terms": len(terms),
                "gates": len(g),
                "status": "EXACT_ARBITRARY_INPUT_ANF",
            }
        )
    # 48-bit full consumer truth checks in all four branch combinations.
    # This is deliberately separate from exact constituent macro proof.
    f = Field(12, 4179)
    rng = np.random.default_rng(20261230)
    states = []
    for a0 in (False, True):
        for d0 in (False, True):
            for _ in range(64):
                a = 0 if a0 else int(rng.integers(1, 4096))
                b = int(rng.integers(0, 4096))
                d = 0 if d0 else int(rng.integers(1, 4096))
                k = int(rng.integers(0, 4096))
                states.append(a | (b << 12) | (d << 24) | (k << 36))
    for degree in (0, 1, 2):
        for mask in (1, 1365, 4095):
            gates = emit_echo_factored(f, mask, degree)
            a = evaluate(gates, states, 48)
            b = [expected(v, 12, 4179, mask, degree) for v in states]
            if np.any(a != b):
                raise ValueError("sampled 48-wire full consumer")
            row = next(
                x
                for x in r["GF4096_factored_resource_examples"]
                if x["degree"] == degree and x["mask"] == mask
            )
            if len(gates) != row["echo_gates"]:
                raise ValueError("receipt counts")
            full12.append(
                {
                    "degree": degree,
                    "mask": mask,
                    "sampled_assignments": len(states),
                    "gates": len(gates),
                }
            )
    return {
        "status": "EXACT_BOUNDED_SMALL_FIELD_AND_MACRO_CHECKS",
        "input_receipt_sha256": hashlib.sha256(Path(receipt).read_bytes()).hexdigest(),
        "GF8_full_basis": small,
        "GF4096_exact_shared_macro": large,
        "GF4096_full_consumer_finite_panel_only": full12,
        "omitted_gate_negative_rejected": True,
        "actual_source_contract_proven": False,
        "global_width_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt")
    a = p.parse_args()
    print(json.dumps(run(a.receipt), indent=2, sort_keys=True))
