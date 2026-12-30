"""Cross-engine independent R4 coefficients and bounded admission."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from apedp_dyn.vqc_batch_verifier import DenseBatchOracle
from apedp_dyn.vqc_exact_oracle import (
    DenseExact,
    ProductBlocksOracle,
    cyclo_sqrt_den_to_exact,
    cyclo_to_exact,
)
from scripts.verify_vqc_r4_batch import SEED, fixtures, sha


def val(q):
    return cyclo_sqrt_den_to_exact(q.numerator, q.hadamards)


def cv(q):
    return cyclo_to_exact(q.coeffs, q.exp)


def run():
    from axiom_gtc import exact_factored_batch_readout as fmodule
    from axiom_gtc.exact_factored_batch_readout import FactoredBatchFrameSimulator
    from scientia_x import quantum_path_discovery as smodule
    from scientia_x.quantum_path_discovery import ResourceLimit, compile_circuit

    modules = [fmodule, smodule]
    sources = {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
    }
    rows = []
    for name, n, gates in fixtures():
        r = random.Random(SEED + n)
        initial = r.randrange(1 << n)
        # Match nonzero initial basis by an explicit X preparation for GTC.
        prefix = [["X", q] for q in range(n) if initial >> q & 1]
        d = DenseExact(n, initial).run(gates)
        o = DenseBatchOracle(d)
        f = FactoredBatchFrameSimulator(n, max_support=8192).run(prefix + gates)
        indices = list(range(1 << n))
        assert [cv(v) for v in f.basis_probabilities(indices)] == o.basis_probabilities(indices)
        stats = f.batch_readout_metrics()
        s = compile_circuit(n, gates, initial_basis=initial)
        matches = 0
        try:
            for i in [0, (1 << n) - 1] + r.sample(indices, 8):
                assert val(s.amplitude(i, branch_budget=32768)) == o.amplitude(i)
                matches += 1
            w = r.sample(range(n), 3)
            m = o.marginal(w)
            for i, e in enumerate(m):
                assert (
                    val(s.marginal({q: (i >> j) & 1 for j, q in enumerate(w)}, branch_budget=32768))
                    == e
                )
                matches += 1
            for j in range(4):
                p = [(q, r.choice(("X", "Y", "Z"))) for q in r.sample(range(n), 3)]
                assert val(s.pauli(p, branch_budget=32768)) == o.pauli(p)
                matches += 1
            status = "EXACT_MATCH"
        except ResourceLimit as exc:
            status = f"RESOURCE_LIMIT:{exc}"
        rows.append(
            {
                "name": name,
                "width": n,
                "initial_basis": initial,
                "source_sha256": sha(gates),
                "factored_basis_checks": len(indices),
                "factored_metrics": stats,
                "scientia_status": status,
                "scientia_checks": matches,
            }
        )
    large = []
    for name, n, prep in (
        ("phase-bell", 128, [["H", 0], ["T", 0], ["CX", 0, 1]]),
        ("biased-bell", 128, [["H", 0], ["T", 0], ["H", 0], ["CX", 0, 1]]),
        ("magic-product", 128, [["H", 0], ["T", 0], ["H", 0]]),
    ):
        k = 1 if name == "magic-product" else 2
        o = ProductBlocksOracle([(k, prep)] * (n // k))
        gates = o.circuit()
        r = random.Random(SEED + n)
        indices = [0, (1 << n) - 1]
        for j in range(30):
            if k == 1:
                indices.append(r.randrange(1 << n))
            else:
                indices.append(sum(3 << (2 * q) for q in range(n // 2) if r.randrange(2)))
        indices.extend([1, 2, 7] if k == 2 else [])
        f = FactoredBatchFrameSimulator(n, max_support=128, max_total_support=512).run(gates)
        expected = [o.amplitude(i) for i in indices]
        assert [cv(v) for v in f.basis_probabilities(indices)] == [a * a.conj() for a in expected]
        s = compile_circuit(n, gates)
        matches = 0
        status = "EXACT_MATCH"
        try:
            # Fewer large amplitude queries; independent partial query on unordered wires.
            for i, a in zip(indices[:8], expected[:8]):
                assert val(s.amplitude(i, branch_budget=4096)) == a
                matches += 1
            w = [n - 1, 0, n // 2]
            for i, e in enumerate(o.marginal(w)):
                assert (
                    val(s.marginal({q: i >> j & 1 for j, q in enumerate(w)}, branch_budget=4096))
                    == e
                )
                matches += 1
            p = [(0, "Y"), (n - 1, "Z")]
            assert val(s.pauli(p, branch_budget=4096)) == o.pauli(p)
            matches += 1
        except ResourceLimit as exc:
            status = f"RESOURCE_LIMIT:{exc}"
        large.append(
            {
                "name": name,
                "width": n,
                "factored_basis_checks": len(indices),
                "factored_metrics": f.batch_readout_metrics(),
                "scientia_status": status,
                "scientia_checks": matches,
                "source_sha256": sha(gates),
            }
        )
    fallback_gates = [["H", 0], ["T", 0], ["H", 0], ["CX", 0, 1], ["H", 2], ["T", 2]]
    f = FactoredBatchFrameSimulator(3, max_chart_terms=1).run(fallback_gates)
    o = DenseBatchOracle(DenseExact(3).run(fallback_gates))
    assert [cv(v) for v in f.basis_probabilities(list(range(8)))] == o.basis_probabilities(range(8))
    fallback = f.batch_readout_metrics()
    f.gate("H", 2)
    o = DenseBatchOracle(DenseExact(3).run(fallback_gates + [["H", 2]]))
    assert [cv(v) for v in f.basis_probabilities(list(range(8)))] == o.basis_probabilities(range(8))
    assert sources == {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
    }
    return {
        "schema": "apedp.vqc-r4-cross/v1",
        "sources": sources,
        "dense": rows,
        "large": large,
        "factor_cap_fallback_metrics": fallback,
        "factor_cap_post_gate_exact": True,
        "no_general_quantum_advantage": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    Path(a.output).write_text(json.dumps(run(), indent=2) + "\n")
