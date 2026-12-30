"""Fresh independent LOOP query route, source admission, reuse, and CLI."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from apedp_dyn.vqc_batch_verifier import DenseBatchOracle, RepeatedLinearOracle
from apedp_dyn.vqc_exact_oracle import DenseExact, cyclo_to_exact
from scripts.verify_vqc_r4_batch import SEED, fixtures, repeated, sha, supported_samples


def cv(v):
    return cyclo_to_exact(tuple(v[0]), v[1])


def run():
    from axiom_loop.quantum import virtual_portfolio_r4 as module
    from axiom_loop.quantum.virtual_portfolio_r4 import PreparedPortfolioR4

    source_hash = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    rows = []
    for name, n, gates in fixtures():
        o = DenseBatchOracle(DenseExact(n).run(gates))
        q = list(range(1 << n))
        p = PreparedPortfolioR4(n, gates, dense_limit=12)
        a = p.query(q)
        b = p.query(q)
        assert a["status"] == b["status"] == "EXACT" and [
            cv(v) for v in a["probabilities"]
        ] == o.basis_probabilities(q)
        assert [cv(v) for v in b["probabilities"]] == o.basis_probabilities(q)
        assert b["metrics"]["backend_compilations"] == 0 and b["metrics"]["repeated_query_batch"]
        assert a["suffix_query_certificate"]["status"] == "EXACT_BASIS_ONLY_MONOMIAL_SUFFIX"
        rows.append(
            {
                "name": name,
                "width": n,
                "source_sha256": sha(gates),
                "basis_checks": 2 * len(q),
                "cold_metrics": a["metrics"],
                "warm_metrics": b["metrics"],
            }
        )
    structured = []
    for n in (6, 9, 63, 126, 255):
        g, c, components = repeated(n)
        o = RepeatedLinearOracle(n, g, c, components)
        tail = [["CCX", 0, 1, n - 1], ["Y", 1], ["T", 2], ["SWAP", 0, n - 1]]

        # Exact forward bit map independent of LOOP inverse. Query source
        # labels before the nonlinear suffix, transport forward by its map.
        def forward(x):
            if x & 3 == 3:
                x ^= 1 << (n - 1)
            x ^= 2
            if (x & 1) != ((x >> (n - 1)) & 1):
                x ^= 1 | (1 << (n - 1))
            return x

        rng = random.Random(SEED + n)
        q = (
            [0, (1 << n) - 1]
            + [rng.randrange(1 << n) for _ in range(12)]
            + supported_samples(g, c, components, rng, 20)
        )
        ask = [forward(i) for i in q]
        p = PreparedPortfolioR4(n, g + tail)
        a = p.query(ask)
        b = p.query(ask)
        assert a["status"] == b["status"] == "EXACT"
        assert [cv(v) for v in a["probabilities"]] == o.basis_probabilities(q)
        assert [cv(v) for v in b["probabilities"]] == o.basis_probabilities(q)
        # Caller result mutation must not affect memoized return.
        a["probabilities"][0] = ((123, 0, 0, 0), 0)
        assert [cv(v) for v in p.query(ask)["probabilities"]] == o.basis_probabilities(q)
        assert b["metrics"]["backend_compilations"] == 0
        structured.append(
            {
                "width": n,
                "source_sha256": sha(g + tail),
                "exact_basis_checks": 3 * len(q),
                "nonzero_expected": sum(x.c != (0, 0, 0, 0) for x in o.basis_probabilities(q)),
                "metrics": a["metrics"],
                "warm": b["metrics"],
            }
        )
    # Explicit invalid receipt mutations to prepared identity and batch tag.
    p = PreparedPortfolioR4(2, [["H", 0], ["CX", 0, 1]])
    q = [0, 3]
    p.query(q)
    v, c, tag = p._batch_cache[tuple(q)]
    p._batch_cache[tuple(q)] = (v, c, "bad")
    try:
        p.query(q)
    except ValueError:
        pass
    else:
        raise ArithmeticError("bad cache tag admitted")
    p = PreparedPortfolioR4(2, [["H", 0], ["CX", 0, 1]])
    p._suffix = ()
    try:
        p.query(q)
    except ValueError:
        pass
    else:
        raise ArithmeticError("changed plan admitted")
    # Actual production command-line entry point on independent fixed circuit.
    with tempfile.TemporaryDirectory() as td:
        x = Path(td) / "input.json"
        y = Path(td) / "result.json"
        cert = Path(td) / "certificate.json"
        gates = [["H", 0], ["T", 0], ["H", 0], ["CCX", 0, 1, 2], ["Y", 2]]
        x.write_text(
            json.dumps(
                {"n": 3, "circuit": gates, "queries": {"basis_probabilities": list(range(8))}}
            )
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "axiom_loop.quantum.virtual_portfolio_r4",
                str(x),
                str(y),
                "--certificate",
                str(cert),
            ],
            capture_output=True,
            check=True,
        )
        a = json.loads(y.read_text())
        assert a["status"] == "EXACT"
        assert [cv(v) for v in a["probabilities"]] == DenseBatchOracle(
            DenseExact(3).run(gates)
        ).basis_probabilities(range(8))
        cli = {
            "return_code": result.returncode,
            "basis_checks": 8,
            "certificate_sha256": hashlib.sha256(cert.read_bytes()).hexdigest(),
        }
    assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == source_hash
    return {
        "schema": "apedp.vqc-r4-loop/v1",
        "source_sha256": source_hash,
        "dense": rows,
        "structured": structured,
        "cache_tag_mutation_rejected": True,
        "plan_mutation_rejected": True,
        "cli": cli,
        "no_general_quantum_advantage": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    Path(a.output).write_text(json.dumps(run(), indent=2) + "\n")
