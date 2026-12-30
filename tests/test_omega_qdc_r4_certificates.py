import random

import pytest

from apedp_dyn.omega_qdc_angle import verify_pauli_rotations
from apedp_dyn.omega_qdc_decode import verify_decoder
from apedp_dyn.omega_qdc_projection import verify_dependencies
from apedp_dyn.omega_qdc_scalable import ARITY
from apedp_dyn.omega_qdc_symbolic import verify_symbolic
from apedp_dyn.omega_qdc_trace import exact_trace, mixed_trace_equal
from apedp_dyn.omega_qdc_unitary import ZERO, add, equal, evolve
from apedp_dyn.omega_qdc_virtual import verify_virtual


def test_trace_crosscheck_dense_and_mutations():
    rng = random.Random(44)
    for _ in range(25):
        n = 3
        g = [
            (o, *rng.sample(range(n), ARITY[o]))
            for o in [rng.choice(["H", "S", "T", "TDG", "CX", "X", "Y", "CZ"]) for _ in range(8)]
        ]
        a = exact_trace(n, g)
        h = a["hadamards"]
        p = tuple(a["ring"])
        den = h // 2
        if h % 2:
            from apedp_dyn.omega_qdc_unitary import sqrt2

            p = sqrt2(p)
            den += 1
        total = ZERO
        e = 0
        for col in range(1 << n):
            v, f = evolve(n, g, col)
            t = v.get(col, ZERO)
            q = max(e, f)
            total = add(tuple(x << (q - e) for x in total), tuple(x << (q - f) for x in t))
            e = q
        assert equal(
            ({0: p}, den) if any(p) else ({}, den), ({0: total}, e) if any(total) else ({}, e)
        )
        assert mixed_trace_equal(n, g, g)
        with pytest.raises(ValueError):
            mixed_trace_equal(n, g, [*g, ("G1",)])
    n = 256
    a = [("H", i) for i in range(n)] + [("T", i) for i in range(n)] + [("H", i) for i in range(n)]
    b = (
        [("H", i) for i in reversed(range(n))]
        + [("T", i) for i in reversed(range(n))]
        + [("H", i) for i in reversed(range(n))]
    )
    assert mixed_trace_equal(n, a, b)["trace"]["work"] > 0
    with pytest.raises(ValueError):
        mixed_trace_equal(n, a, [*b, ("T", 0)])


def test_nonlinear_independent_arbitrary_targets_and_phase():
    p = {"schema": "axiom.qdc.symbolic/v1", "inputs": 32, "outputs": [[7]], "phase": [3]}
    g = [("CCX", 0, 1, 33), ("CCX", 2, 33, 32), ("CCX", 0, 1, 33), ("CZ", 0, 1)]
    assert verify_symbolic(p, 34, g)["width"] == 34
    for bad in (g[:-1], g[:2] + g[3:], [*g, ("X", 32)]):
        with pytest.raises(ValueError):
            verify_symbolic(p, 34, bad)


def test_virtual_and_projection_proof_reject_mutations():
    e = [(33, (0, 840), None, None), (33, (840, 1), None, None), (80, (840,), 11, None)]
    r = {
        "steps": [
            {"open": [840], "close": [], "pre": [], "body": []},
            {"open": [], "close": [], "pre": [], "body": [(33, (0, 1), None, None)]},
            {"open": [], "close": [840], "pre": [(33, (0, 840), None, None)], "body": [e[2]]},
        ],
        "tail": [],
        "ranges": [(840, 0, 2)],
    }
    assert verify_virtual(e, {0: [840]}, r)["phase_preserved"]
    r["steps"][1]["body"] = []
    with pytest.raises(ValueError):
        verify_virtual(e, {0: [840]}, r)
    assert verify_dependencies(e, {0: [840]}, {1: {840: [0]}})["checkpoints"]
    with pytest.raises(ValueError):
        verify_dependencies(e, {0: [840]}, {1: {840: [1]}})


def test_pauli_multi_error_contract():
    p = [("XZ", 0, 1), ("YY", 0, 1)]
    r = verify_pauli_rotations(2, p, [[], []], 0)
    # Rigorous interval upper bound for exact zero may round to 1 ppb
    assert r["error_upper_ppb"] == 0
    with pytest.raises(ValueError):
        verify_pauli_rotations(2, [("ZZ", 1, 3)], [[]], 1)


def test_ml_decode_reference_and_invalid_pair():
    def m(s):
        return sum(
            (int(c in "XY") << i) | (int(c in "ZY") << (len(s) + i)) for i, c in enumerate(s)
        )

    c = [m(s) for s in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")]
    lx = m("XXXXX")
    lz = m("ZZZZZ")
    a = verify_decoder(5, c, lx, lz, [9850, 20, 120, 10])
    assert a == verify_decoder(5, c, lx, lz, [9850, 20, 120, 10], exhaustive=True)
    with pytest.raises(ValueError):
        verify_decoder(5, c, lx, lx, [9850, 20, 120, 10])
