"""Fresh independent all-label nonlinear reversible and mixed-window controls."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from apedp_dyn.vqc_batch_verifier import (
    verify_reversible_synthesis,
    verify_reversible_window_splices,
)
from apedp_dyn.vqc_exact_oracle import E0, DenseExact


def target(n, g, x):
    d = DenseExact(n, initial_basis=x).run(g)
    return next(i for i, v in enumerate(d.v) if v != E0)


def run():
    from axiom_loop.quantum import reversible_designer as module
    from axiom_loop.quantum.reversible_designer import monomial_toggle, synthesize

    src = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    rows = []
    for degree in (3, 4, 5):
        n = degree + 2
        g = monomial_toggle(n, list(range(degree)), degree)
        for x in range(1 << n):
            y = x ^ (int((x & ((1 << degree) - 1)) == ((1 << degree) - 1)) << degree)
            assert target(n, g, x) == y
        rows.append({"degree": degree, "width": n, "basis_labels": 1 << n, "gates": len(g)})
    rng = random.Random(202701051)
    synth = []
    for j in range(4):
        n = 5
        g = []
        for i in range(10):
            op = rng.choice(("X", "CX", "CCX", "SWAP"))
            arity = 3 if op == "CCX" else 1 if op == "X" else 2
            g.append([op, *rng.sample(range(n), arity)])
        r = synthesize(n, g, candidate_budget=12)
        p = verify_reversible_synthesis(n, g, r["selected"])
        assert all(target(n, g, x) == target(n, r["selected"], x) for x in range(1 << n))
        synth.append({"status": r["status"], "basis_labels": 1 << n, "proof": p})
    for a, b in (([["H", 0]], []), ([["X", 0]], [])):
        try:
            verify_reversible_synthesis(3, a, b)
        except ValueError:
            pass
        else:
            raise ArithmeticError("invalid admitted")
    a = [["H", 0], ["CX", 0, 2], ["CX", 0, 2], ["T", 1]]
    b = [["H", 0], ["T", 1]]
    sp = [{"start": 1, "end": 3, "wires": [0, 2], "candidate": []}]
    p = verify_reversible_window_splices(3, a, b, sp)
    assert p["coherent_unitary_equality"]
    assert all(DenseExact(3, x).run(a).v == DenseExact(3, x).run(b).v for x in range(8))
    try:
        verify_reversible_window_splices(3, a, [["H", 0]], sp)
    except ValueError:
        pass
    else:
        raise ArithmeticError("changed mixed gate admitted")
    assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == src
    return {
        "schema": "apedp.vqc-r5-reversible/v1",
        "source_sha256": src,
        "dirty_monomials": rows,
        "synthesis": synth,
        "mixed_window": p,
        "mutation_phase_rejected": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(), indent=2) + "\n")
