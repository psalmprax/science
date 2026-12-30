"""Reproduce every seeded sample independently from dense joint probabilities."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from apedp_dyn.vqc_exact_oracle import E0, E1, DenseExact, Exact, cyclo_sqrt_den_to_exact
from scripts.verify_vqc_r4_batch import SEED, sha


def sign(a):
    assert a.c[2:] == (0, 0)
    x, y = a.c[:2]
    if x >= 0 and y >= 0:
        return int(x != 0 or y != 0)
    if x <= 0 and y <= 0:
        return -int(x != 0 or y != 0)
    # Opposite signs, compare squared positive magnitudes exactly.
    return (1 if x > 0 else -1) * (1 if x * x > 2 * y * y else -1)


def sub(a, b):
    return a + Exact(tuple(-i for i in b.c), b.k)


def times(a, k):
    return Exact(tuple(x * k for x in a.c), a.k)


def draw_exact(n, d, r):
    if n == E0:
        return 0, 0
    if n == d:
        return 1, 0
    x = 0
    for k in range(1, 257):
        x = 2 * x + r.getrandbits(1)
        if sign(sub(times(n, 1 << k), times(d, x))) <= 0:
            return 0, k
        if sign(sub(times(n, 1 << k), times(d, x + 1))) >= 0:
            return 1, k
    raise ArithmeticError("random bit cap")


def run():
    from scientia_x import quantum_path_discovery as module
    from scientia_x.quantum_path_discovery import ResourceLimit, compile_circuit

    source_hash = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    rows = []
    for j in range(6):
        n = 8
        r = random.Random(SEED + j)
        perm = list(range(n))
        r.shuffle(perm)
        blocks = [perm[:3], perm[3:5], perm[5:]]
        gates = []
        for i, w in enumerate(blocks):
            a, b = w[:2]
            gates.extend([["H", a], ["T", a], ["H", a], ["CX", a, b], ["Y", b], ["S", a]])
            if len(w) == 3:
                gates.extend([["H", w[2]], ["CCZ", a, b, w[2]], ["H", w[2]]])
        init = r.randrange(1 << n)
        d = DenseExact(n, init).run(gates)
        s = compile_circuit(n, gates, initial_basis=init)
        wires = perm[::-1] if j % 2 else [perm[k] for k in (0, 3, 5, 1, 7, 4)]
        probs = d.marginal(wires)
        # Compute independent probability mass for every global prefix by
        # summing the full measured marginal (not factor-local code).
        prefix_probs = {(0, 0): E1}
        for k in range(1, len(wires) + 1):
            for x in range(1 << k):
                p = E0
                for i in range(x, len(probs), 1 << k):
                    p = p + probs[i]
                prefix_probs[k, x] = p
        r = random.Random(SEED)
        expected = []
        bits = 0
        for _ in range(512):
            x = 0
            for k in range(len(wires)):
                one = prefix_probs[k + 1, x | (1 << k)]
                parent = prefix_probs[k, x]
                a, b = draw_exact(one, parent, r)
                bits += b
                x |= a << k
            expected.append(x)
        got = s.sample(512, wires, seed=SEED)
        assert got["labels"] == expected and got["stats"]["random_bits"] == bits
        # Source-bound exact measurement probabilities on every outcome.
        for i, v in enumerate(probs):
            m = s.marginal({q: (i >> k) & 1 for k, q in enumerate(wires)})
            assert cyclo_sqrt_den_to_exact(m.numerator, m.hadamards) == v
        rows.append(
            {
                "width": n,
                "initial_basis": init,
                "wires": wires,
                "gate_sha256": sha(gates),
                "exact_marginals": len(probs),
                "exact_seeded_labels": len(expected),
                "stats": got["stats"],
            }
        )
    try:
        s.sample(1, wires, seed=SEED, query_limit=0)
    except ResourceLimit:
        cap = True
    else:
        raise ArithmeticError("zero query cap admitted")
    assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == source_hash
    return {
        "schema": "apedp.vqc-r4-scientia-sampling/v1",
        "source_sha256": source_hash,
        "rows": rows,
        "exact_labels": sum(r["exact_seeded_labels"] for r in rows),
        "exact_marginals": sum(r["exact_marginals"] for r in rows),
        "zero_query_cap_rejected": cap,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    Path(a.output).write_text(json.dumps(run(), indent=2) + "\n")
