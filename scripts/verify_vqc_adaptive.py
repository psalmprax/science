"""Cross-repository exact VQC challenger panel; independent APEDP expectations.

The finite panel is seeded and fixed before execution; structured cases have
provable amplitude/Pauli identities. Dense reference is capped; large cases
use explicitly restricted analytic or factorized families. Resource limits
are separate from correctness failures. No general quantum advantage claim.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from random import Random

from apedp_dyn.vqc_exact_oracle import (
    E1,
    DenseExact,
    DiagonalGraphOracle,
    GHZOracle,
    LinearTailOracle,
    ProductBlocksOracle,
    cyclo_sqrt_den_to_exact,
    cyclo_to_exact,
)
from apedp_dyn.vqc_rewrite_verifier import digest, verify_rewrite

PHASE_FORMS = {
    0: (),
    1: ("T",),
    2: ("S",),
    3: ("S", "T"),
    4: ("Z",),
    5: ("Z", "T"),
    6: ("SDG",),
    7: ("TDG",),
}


def primitive(circuit):
    out = []
    for g in circuit:
        if g[0] == "P8":
            out.extend([[op, g[1]] for op in PHASE_FORMS[g[2] % 8]])
        else:
            out.append(list(g))
    return out


def cases():
    rng = Random(20261230)
    for n in (3, 4, 5, 6, 8):
        for j in range(5):
            gates = []
            for _ in range(18 + 3 * j):
                op = rng.choice(
                    ("H", "X", "Y", "S", "SDG", "T", "TDG", "Z", "CX", "CZ", "CCX", "CCZ", "SWAP")
                )
                k = 3 if op in ("CCX", "CCZ") else 2 if op in ("CX", "CZ", "SWAP") else 1
                gates.append([op, *rng.sample(range(n), k)])
            o = DenseExact(n).run(gates)
            yield f"mixed-{n}-{j}", n, gates, o, "dense_exact_clifford_t", None
    # H after non-Clifford diagonal gates creates interference; exact small.
    for j in range(4):
        n = 6
        gates = [["H", q] for q in range(n)]
        for q in range(n):
            gates.extend([["T", q], ["CZ", q, (q + 1) % n]])
        gates.extend([["CCZ", 0, 2, 4], ["H", 1], ["CCX", 1, 3, 5], ["H", 5], ["TDG", j]])
        yield (
            f"interference-{j}",
            n,
            gates,
            DenseExact(n).run(gates),
            "dense_exact_nonclifford_interference",
            None,
        )
    for n in (5, 8, 10):
        for j in range(2):
            gates = [["H", q] for q in range(n)] + [["T", q] for q in range(n)]
            for q in range(n - 1):
                gates += [["CX", q, q + 1], ["H", q], ["T", q]]
            gates += [
                ["CCZ", 0, n // 2, n - 1],
                ["CCX", n - 1, n // 2, 0],
                ["H", j],
                ["TDG", n - 1],
            ]
            yield (
                f"connected-post-product-{n}-{j}",
                n,
                gates,
                DenseExact(n).run(gates),
                "dense_exact_connected_magic_mixing",
                None,
            )
    # Clifford conjugation of product magic produces nonlocal frame
    # correlations; subsequent inverse Clifford should recover product.
    for n in (6, 8):
        cliff = [["CX", q, q + 1] for q in range(n - 1)] + [["CZ", 0, n - 1], ["H", n // 2]]
        gates = (
            [["H", q] for q in range(n)]
            + [["T", q] for q in range(n)]
            + cliff
            + cliff[::-1]
            + [["TDG", 0], ["H", 0]]
        )
        yield (
            f"conjugated-product-{n}",
            n,
            gates,
            DenseExact(n).run(gates),
            "dense_exact_clifford_frame_product",
            None,
        )
    for n in (32, 64, 128, 256):
        o = GHZOracle(n, 1 if n % 128 else 3)
        yield f"ghz-{n}", n, o.circuit(), o, "analytic_ghz_two_support", None
    for n in (32, 64, 128):
        phases = [0] * n
        for q in rng.sample(range(n), 4):
            phases[q] = rng.choice((1, 3, 5, 7))
        edges = [(q, q + 1) for q in range(n - 1)] + [(q, q + 3) for q in range(0, n - 3, 5)]
        o = DiagonalGraphOracle(n, edges, phases)
        yield f"graph-{n}-four-T", n, o.circuit(), o, "analytic_full_support_graph", None
    for n in (32, 64, 128):
        phases = [1 if q % 2 else 3 for q in range(n)]
        o = DiagonalGraphOracle(n, [(q, q + 1) for q in range(n - 1)], phases)
        yield (
            f"graph-{n}-dense-T-stress",
            n,
            o.circuit(),
            o,
            "analytic_full_support_graph_many_T",
            256,
        )
    for n in (64, 128):
        b = ProductBlocksOracle([(1, [["H", 0], ["T", 0], ["H", 0]])] * n)
        o = LinearTailOracle(b, [["CX", q, q + 1] for q in range(n - 1)])
        yield (
            f"connected-magic-linear-tail-{n}",
            n,
            o.circuit(),
            o,
            "analytic_linear_permutation_of_product_magic",
            256,
        )
    for blocks in (8, 16, 32):
        block = (2, [["H", 0], ["CX", 0, 1], ["T", 1], ["H", 1], ["SDG", 0], ["CX", 1, 0]])
        o = ProductBlocksOracle([block] * blocks)
        yield (
            f"product-entangled-{blocks * 2}",
            blocks * 2,
            o.circuit(),
            o,
            "analytic_disjoint_nonclifford_blocks",
            256 if blocks > 8 else None,
        )


def query_plan(name, n, o):
    rng = Random(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))
    if n <= 5:
        indices = list(range(1 << n))
    elif n <= 8:
        indices = sorted(set([0, (1 << n) - 1, *rng.sample(range(1 << n), min(24, 1 << n))]))
    else:
        indices = list(dict.fromkeys([0, (1 << n) - 1, 1, 1 << (n - 1), rng.getrandbits(n)]))
    paulis = [[(0, "Z")], [(0, "X")], [(0, "Y")], [(0, "Z"), (n - 1, "Z")]]
    if n <= 8:
        for i in range(12):
            paulis.append(
                [(q, rng.choice(("X", "Y", "Z"))) for q in rng.sample(range(n), rng.randint(1, n))]
            )
    elif isinstance(o, GHZOracle):
        paulis.extend([[(q, "X") for q in range(n)], [(0, "Y")] + [(q, "X") for q in range(1, n)]])
    elif isinstance(o, DiagonalGraphOracle):
        for q in (0, n // 2, n - 1):
            nb = [b if a == q else a for a, b in o.edges if q in (a, b)]
            paulis.extend([[(q, p)] + [(t, "Z") for t in nb] for p in ("X", "Y")])
    else:
        paulis.extend([[(0, "X"), (1, "Z")], [(0, "Y"), (1, "X"), (n - 2, "X"), (n - 1, "Y")]])
    wires = [0, n - 1] if n < 3 else [0, n // 2, n - 1]
    marginal = o.marginal(wires)
    return indices, paulis, wires, marginal


def exact_record(x):
    return x.as_json()


def masks(p):
    x = sum(1 << q for q, s in p if s in ("X", "Y"))
    z = sum(1 << q for q, s in p if s in ("Z", "Y"))
    return x, z


def validate_one(name, n, gates, oracle, kind, stress_cap, backends):
    gates = primitive(gates)
    indices, paulis, wires, marginal = query_plan(name, n, oracle)
    row = {
        "name": name,
        "width": n,
        "circuit_sha256": digest(gates),
        "gate_count": len(gates),
        "oracle": kind,
        "full_state_entries": 1 << n,
        "dense_complex128_bytes": 16 * (1 << n),
        "basis_query_count": len(indices),
        "pauli_query_count": len(paulis),
        "partial_marginal_queries": len(marginal),
        "backends": {},
        "fixture": {
            "circuit": gates,
            "basis_queries_hex": [hex(x) for x in indices],
            "exact_amplitudes": [exact_record(oracle.amplitude(x)) for x in indices],
            "paulis": paulis,
            "exact_pauli": [exact_record(oracle.pauli(p)) for p in paulis],
            "partial_wires": wires,
            "exact_marginal": [exact_record(x) for x in marginal],
        },
    }
    for engine in ("gtc", "gtc-factored"):
        if engine not in backends:
            continue
        from axiom_gtc.exact_frame_simulator import ExactFrameSimulator, FactoredFrameSimulator

        cap = stress_cap or 4096
        s = (
            ExactFrameSimulator(n, max_support=cap, max_steps=6000)
            if engine == "gtc"
            else FactoredFrameSimulator(
                n, max_support=cap, max_total_support=max(4 * n, cap), max_steps=6000
            )
        )
        t = time.perf_counter()
        matched = 0
        try:
            s.run(gates)
            if cyclo_to_exact(s.norm_squared().coeffs, s.norm_squared().exp) != E1:
                raise ArithmeticError("GTC norm")
            for x in indices:
                got = s.basis_probability(x)
                e = cyclo_to_exact(got.coeffs, got.exp)
                a = oracle.amplitude(x)
                if e != a.conj() * a:
                    raise ArithmeticError(
                        f"GTC basis mismatch {name} {x} expected {a.conj() * a} got {e}"
                    )
                matched += 1
            for p in paulis:
                a, b = masks(p)
                got = s.pauli_expectation(a, b)
                e = cyclo_to_exact(got.coeffs, got.exp)
                if e != oracle.pauli(p):
                    raise ArithmeticError(
                        f"GTC Pauli mismatch {name} {p} expected {oracle.pauli(p)} got {e}"
                    )
                matched += 1
            row["backends"][engine] = {
                "status": "EXACT_MATCH",
                "matches": matched,
                "metrics": s.metrics(),
                "elapsed_seconds": time.perf_counter() - t,
            }
        except ValueError as exc:
            if "budget exceeded" not in str(exc):
                raise
            row["backends"][engine] = {
                "status": "EXPLICIT_RESOURCE_LIMIT",
                "message": str(exc),
                "matches_before_limit": matched,
                "support_cap": cap,
                "metrics": s.metrics(),
                "elapsed_seconds": time.perf_counter() - t,
            }
    if "scientia" in backends:
        from scientia_x.quantum_path_discovery import ResourceLimit, compile_circuit

        t = time.perf_counter()
        matched = 0
        worst = 0
        try:
            s = compile_circuit(n, gates)
            for x in indices:
                got = s.amplitude(x, branch_budget=16384)
                e = cyclo_sqrt_den_to_exact(got.numerator, got.hadamards)
                if e != oracle.amplitude(x):
                    raise ArithmeticError(
                        f"SCI amplitude mismatch {name} {x} expected {oracle.amplitude(x)} got {e}"
                    )
                matched += 1
                worst = max(worst, got.stats["branches"])
            for i, a in enumerate(marginal):
                got = s.marginal(
                    {q: (i >> j) & 1 for j, q in enumerate(wires)}, branch_budget=16384
                )
                e = cyclo_sqrt_den_to_exact(got.numerator, got.hadamards)
                if e != a:
                    raise ArithmeticError(f"SCI marginal mismatch {name} {i} expected {a} got {e}")
                matched += 1
                worst = max(worst, got.stats["branches"])
            for p in paulis:
                got = s.pauli(p, branch_budget=16384)
                e = cyclo_sqrt_den_to_exact(got.numerator, got.hadamards)
                if e != oracle.pauli(p):
                    raise ArithmeticError(
                        f"SCI Pauli mismatch {name} {p} expected {oracle.pauli(p)} got {e}"
                    )
                matched += 1
                worst = max(worst, got.stats["branches"])
            row["backends"]["scientia"] = {
                "status": "EXACT_MATCH",
                "matches": matched,
                "max_query_branches": worst,
                "hadamards": s.hadamards,
                "phase_terms": len(s.phase),
                "elapsed_seconds": time.perf_counter() - t,
            }
        except ResourceLimit as exc:
            row["backends"]["scientia"] = {
                "status": "EXPLICIT_RESOURCE_LIMIT",
                "message": str(exc),
                "matches_before_limit": matched,
                "max_query_branches": worst,
                "elapsed_seconds": time.perf_counter() - t,
            }
    if "loop-rewrite" in backends:
        from axiom_loop.quantum.virtual_portfolio import remap_basis, rewrite

        t = time.perf_counter()
        r = rewrite(n, gates)
        cert = verify_rewrite(r)
        # Re-execute only dense bounded cases for exact full-map permutation
        # validation independent of proposer rules. Larger proofs are local.
        if n <= 8:
            s = DenseExact(n).run(r["selected"])
            for x in range(1 << n):
                if s.amplitude(remap_basis(x, r["output_permutation"])) != oracle.amplitude(x):
                    raise ArithmeticError("LOOP rewrite exact map")
        row["backends"]["loop-rewrite"] = {
            **cert,
            "full_dense_basis_checked": (1 << n) if n <= 8 else None,
            "elapsed_seconds": time.perf_counter() - t,
        }
    if "loop-cached" in backends:
        from axiom_loop.quantum.virtual_portfolio import _execute, execute

        t = time.perf_counter()
        spec = {"n": n, "circuit": gates, "queries": {"basis_probabilities": indices}}
        r = execute(
            spec, path_branch_budget=16384, frame_support_cap=stress_cap or 4096, dense_limit=12
        )
        if r["query_sha256"] != digest(spec):
            raise ArithmeticError("LOOP source query binding")
        if r["status"] == "EXACT":
            if not r["component_certificate"].get("local_projection_checked"):
                raise ArithmeticError("LOOP local projection admission missing")
            for x, v in zip(indices, r["probabilities"]):
                a = oracle.amplitude(x)
                e = cyclo_to_exact(tuple(v[0]), v[1])
                if e != a.conj() * a:
                    raise ArithmeticError(f"LOOP cached probability mismatch {name} {x}")
            uncached = None
            if name.startswith("product-entangled-"):
                base = _execute(
                    spec,
                    path_branch_budget=16384,
                    frame_support_cap=stress_cap or 4096,
                    dense_limit=12,
                    share_identical=False,
                )
                if base["status"] != "EXACT" or base["probabilities"] != r["probabilities"]:
                    raise ArithmeticError("LOOP cache changed result")
                uncached = len(base["executions"])
            row["backends"]["loop-cached"] = {
                "status": "EXACT_MATCH",
                "matches": len(indices),
                "factor_count": len(r["factors"]),
                "execution_count": len(r["executions"]),
                "identical_factor_reuses": r["identical_factor_reuses"],
                "uncached_execution_count": uncached,
                "backend_counts": r["backend_counts"],
                "fallback_ledger": [
                    z for e in r["executions"] for z in e["result"].get("ledger", [])
                ],
                "elapsed_seconds": time.perf_counter() - t,
            }
        elif r["status"] == "BOUNDED_STOP":
            row["backends"]["loop-cached"] = {
                "status": "EXPLICIT_RESOURCE_LIMIT",
                "matches": 0,
                "elapsed_seconds": time.perf_counter() - t,
            }
        else:
            raise ArithmeticError("LOOP result status")
    return row


def run(backends):
    from importlib import import_module

    modules = {
        "gtc": "axiom_gtc.exact_frame_simulator",
        "gtc-factored": "axiom_gtc.exact_frame_simulator",
        "scientia": "scientia_x.quantum_path_discovery",
        "loop-rewrite": "axiom_loop.quantum.virtual_portfolio",
        "loop-cached": "axiom_loop.quantum.virtual_portfolio",
    }
    paths = {modules[x]: Path(import_module(modules[x]).__file__) for x in backends}
    source_hash = lambda: {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()}
    pinned_before = source_hash()
    rows = []
    for case in cases():
        row = validate_one(*case, backends)
        rows.append(row)
        print(
            row["name"],
            {k: v.get("status") for k, v in row["backends"].items()},
            file=__import__("sys").stderr,
            flush=True,
        )
    stats = {}
    for b in backends:
        s = [r["backends"][b] for r in rows]
        stats[b] = {
            "rows": len(s),
            "statuses": {
                k: sum(v["status"] == k for v in s) for k in sorted({v["status"] for v in s})
            },
            "exact_query_matches": sum(v.get("matches", 0) for v in s),
            "bounded_full_basis_checks": sum((v.get("full_dense_basis_checked") or 0) for v in s),
        }
    if source_hash() != pinned_before:
        raise ValueError("backend source changed during validation")
    return {
        "backend_source_file_sha256": pinned_before,
        "status": "INDEPENDENT_EXACT_ADVERSARIAL_VQC_PANEL",
        "case_count": len(rows),
        "results": stats,
        "cases": rows,
        "dense_reference_qubit_cap": DenseExact.MAX_QUBITS,
        "arbitrary_large_universal_simulation_proven": False,
        "quantum_advantage_claimed": False,
        "timing_scope": "single local Python wall clock; not a controlled performance comparison",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--backend",
        action="append",
        choices=["gtc", "gtc-factored", "scientia", "loop-rewrite", "loop-cached"],
    )
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).write_text(
        json.dumps(
            run(a.backend or ["gtc", "gtc-factored", "scientia", "loop-rewrite", "loop-cached"]),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
