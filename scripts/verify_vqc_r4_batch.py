"""Frozen-seed R4 independent challenger; exact arithmetic, not timing claims."""

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from apedp_dyn.vqc_batch_verifier import DenseBatchOracle, RepeatedLinearOracle
from apedp_dyn.vqc_exact_oracle import (
    E0,
    E1,
    DenseExact,
    LinearTailOracle,
    ProductBlocksOracle,
    cyclo_to_exact,
)

SEED = 202701041


def fixtures():
    r = random.Random(SEED)
    for n in (4, 5, 6, 7, 8, 9):
        for j in range(3):
            gates = [["H", q] for q in range(n)]
            for k in range(24 + j * 8):
                op = r.choice(("H", "Y", "S", "SDG", "T", "TDG", "CX", "CZ", "CCZ", "CCX", "SWAP"))
                a = 3 if op in ("CCX", "CCZ") else 2 if op in ("CX", "CZ", "SWAP") else 1
                gates.append([op, *r.sample(range(n), a)])
            yield f"mixed-{n}-{j}", n, gates
    for n in (4, 6, 8):
        gates = (
            [["H", q] for q in range(n)]
            + [["T", q] for q in range(n)]
            + [["CCZ", q, q + 1, q + 2] for q in range(n - 2)]
            + [["H", q] for q in range(n)]
        )
        yield f"dense-interference-{n}", n, gates


def repeated(n):
    r = random.Random(SEED + n)
    block = [
        ["H", 0],
        ["T", 0],
        ["CX", 0, 1],
        ["H", 1],
        ["S", 1],
        ["CCX", 0, 1, 2],
        ["H", 2],
        ["TDG", 2],
    ]
    block2 = [["H", 0], ["S", 0], ["CX", 0, 1], ["Y", 1], ["H", 2], ["CCZ", 0, 1, 2], ["T", 2]]
    perm = list(range(n))
    r.shuffle(perm)
    comps = [
        {"wires": perm[k : k + 3], "gates": block if k % 2 else block2} for k in range(0, n, 3)
    ]
    source = []
    # Interleave blocks to forbid assumptions of contiguous circuit segments.
    for j in range(max(len(c["gates"]) for c in comps)):
        for c in comps:
            if j < len(c["gates"]):
                op, *w = c["gates"][j]
                source.append([op, *[c["wires"][q] for q in w]])
    cut = len(source)
    for j in range(n - 1):
        source.append(["CX", j, j + 1])
    for j in range(n // 2):
        source.append(["SWAP", j, n - 1 - j])
    for j in range(n):
        source.append(["CX", *r.sample(range(n), 2)])
    return source, cut, comps


def supported_samples(source, cut, components, r, count):
    choices = []
    for c in components:
        o = DenseExact(len(c["wires"])).run(c["gates"])
        choices.append([i for i, a in enumerate(o.v) if a != E0])
    out = []
    for _ in range(count):
        x = 0
        for c, valid in zip(components, choices):
            a = r.choice(valid)
            x |= sum(((a >> j) & 1) << q for j, q in enumerate(c["wires"]))
        for op, a, b in source[cut:]:
            if op == "CX" and x >> a & 1:
                x ^= 1 << b
            elif op == "SWAP" and (x >> a & 1) != (x >> b & 1):
                x ^= (1 << a) | (1 << b)
        out.append(x)
    return out


def convert(c):
    return cyclo_to_exact(c.coeffs, c.exp)


def sha(v):
    return hashlib.sha256(json.dumps(v, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def run():
    from axiom_gtc import exact_batch_readout as module
    from axiom_gtc.exact_batch_readout import BatchFrameSimulator

    source_hash = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    rows = []
    for name, n, gates in fixtures():
        d = DenseExact(n).run(gates)
        v = DenseBatchOracle(d)
        s = BatchFrameSimulator(n, max_support=8192).run(gates)
        # Full basis incl reversed/repeated query order and exact coefficient values.
        query = list(range(1 << n)) + [1, 0, 1]
        expect = v.basis_probabilities(query)
        got = [convert(c) for c in s.basis_probabilities(query)]
        assert got == expect, (name, "basis")
        assert sum(expect[: 1 << n], E0) == E1
        # Same flip mask, dense Z-family independently validated against old oracle.
        r = random.Random(SEED + n)
        x = r.randrange(1 << n)
        zlist = list(range(min(1 << n, 64)))

        def p(z):
            return [
                (q, "Y" if (x & z) >> q & 1 else "X" if x >> q & 1 else "Z")
                for q in range(n)
                if (x | z) >> q & 1
            ]

        t = time.perf_counter()
        old = [d.pauli(p(z)) for z in zlist]
        oldt = time.perf_counter() - t
        t = time.perf_counter()
        new = [v.pauli_masks(x, z) for z in zlist]
        newt = time.perf_counter() - t
        assert old == new
        for z, e in zip(zlist, new):
            assert convert(s.pauli_expectation(x, z)) == e
        wires = list(reversed(range(min(n, 4))))
        assert v.marginal(wires) == d.marginal(wires)
        # Check cache invalidation including phase-sensitive final H.
        s.gate("H", 0)
        d.apply(["H", 0])
        assert [convert(c) for c in s.basis_probabilities(query)] == DenseBatchOracle(
            d
        ).basis_probabilities(query)
        rows.append(
            {
                "name": name,
                "width": n,
                "circuit": gates,
                "circuit_sha256": sha(gates),
                "basis_checks": 2 * len(query),
                "pauli_checks": len(zlist),
                "marginal_entries": 1 << len(wires),
                "old_pauli_seconds": oldt,
                "batch_walsh_seconds": newt,
                "exact_basis_sha256": sha([a.as_json() for a in expect]),
                "oracle": v.stats(),
            }
        )
    repeat = []
    for n in (6, 9, 63, 126, 255):
        source, cut, comps = repeated(n)
        t = time.perf_counter()
        o = RepeatedLinearOracle(n, source, cut, comps)
        prep = time.perf_counter() - t
        r = random.Random(SEED + n)
        queries = (
            [0, (1 << n) - 1]
            + [r.randrange(1 << n) for _ in range(8)]
            + supported_samples(source, cut, comps, r, 16)
        )
        assert all(o.amplitude(i) != E0 for i in queries[-16:])

        def random_p():
            return [(q, r.choice(("X", "Y", "Z"))) for q in r.sample(range(n), min(n, 8))]

        paulis = [random_p() for _ in range(16)]
        wires = r.sample(range(n), min(n, 5))
        assert sum(o.marginal(wires), E0) == E1
        if n <= 9:
            dense = DenseExact(n).run(source)
            assert all(o.amplitude(i) == dense.amplitude(i) for i in range(1 << n))
            assert all(o.pauli(p) == dense.pauli(p) for p in paulis)
            assert o.marginal(wires) == dense.marginal(wires)
        else:
            # independent old analytic method over a wire permutation at the
            # input followed by the same reversible bit map.
            ordered = [(3, c["gates"]) for c in comps]
            oldbase = ProductBlocksOracle(ordered)
            order = [q for c in comps for q in c["wires"]]
            # Build permutation SWAPs from contiguous initial coordinates.
            positions = list(range(n))
            inv = list(range(n))
            swaps = []
            for q, target in enumerate(order):
                j = inv[target]
                if j != q:
                    swaps.append(["SWAP", q, j])
                    a, b = positions[q], positions[j]
                    positions[q], positions[j] = b, a
                    inv[a], inv[b] = j, q
            # positions map output physical to original, desired inverse permutation
            old = LinearTailOracle(oldbase, list(reversed(swaps)) + source[cut:])
            assert all(o.amplitude(i) == old.amplitude(i) for i in queries)
            assert all(o.pauli(p) == old.pauli(p) for p in paulis)
            assert o.marginal(wires) == old.marginal(wires)
        repeat.append(
            {
                "width": n,
                "source_sha256": sha(source),
                "source": source,
                "cut": cut,
                "components": comps,
                "receipt": o.receipt(),
                "setup_seconds": prep,
                "amplitude_queries": (1 << n) if n <= 9 else len(queries),
                "pauli_queries": len(paulis),
                "marginal_entries": 1 << len(wires),
                "expected_queries": [
                    {"index": i, "amplitude": o.amplitude(i).as_json()} for i in queries
                ],
            }
        )
    assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == source_hash
    return {
        "schema": "apedp.vqc-r4-batch/v1",
        "seed": SEED,
        "gtc_source_sha256": source_hash,
        "dense": rows,
        "repeat": repeat,
        "dense_case_count": len(rows),
        "basis_checks": sum(r["basis_checks"] for r in rows),
        "pauli_checks": sum(r["pauli_checks"] for r in rows),
        "marginal_entries": sum(r["marginal_entries"] for r in rows),
        "median_verifier_pauli_batch_speedup": statistics.median(
            r["old_pauli_seconds"] / r["batch_walsh_seconds"] for r in rows
        ),
        "no_general_quantum_advantage": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    Path(a.output).write_text(json.dumps(run(), indent=2) + "\n")
