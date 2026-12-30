"""Independently reconstruct every output probability from exact affine fibers."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from apedp_dyn.vqc_exact_oracle import E0, DenseExact, Exact, GHZOracle, cyclo_to_exact
from scripts.verify_vqc_r4_batch import SEED, fixtures, sha


def cv(q):
    return cyclo_to_exact(q.coeffs, q.exp)


def run():
    from axiom_gtc import exact_affine_sampling as module
    from axiom_gtc.exact_affine_sampling import AffineSampleFrameSimulator
    from axiom_gtc.exact_component_readout import ComponentFrameSimulator

    source_hash = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    rows = []
    for name, n, gates in fixtures():
        s = AffineSampleFrameSimulator(n, max_support=8192).run(gates)
        d = DenseExact(n).run(gates)
        original = ComponentFrameSimulator._distribution_sampler
        tables = []

        def capture(self, table):
            tables.append(tuple(cv(x) for x in table))
            return original(self, table)

        with patch.object(ComponentFrameSimulator, "_distribution_sampler", capture):
            nd, choose, groups = s._prepare_sampler()
        expected = [E0] * (1 << n)
        hits = [0] * (1 << n)
        assert len(tables) == len(groups) + 1
        for j, (syndrome, echelon, free, draw) in enumerate(groups):
            table = tables[j]
            assert sum(table, E0) == tables[-1][j]
            # Enumerate output words independently; every admitted affine fiber
            # consists of exactly 2**free_dimension outputs satisfying rows.
            for k, mass in enumerate(table):
                rhs = syndrome | (k << nd)
                matching = [
                    x
                    for x in range(1 << n)
                    if all(
                        (r & x).bit_count() % 2 == (c & rhs).bit_count() % 2
                        for _, (r, c) in echelon
                    )
                ]
                assert len(matching) == 1 << free.bit_count()
                for x in matching:
                    hits[x] += 1
                    expected[x] = expected[x] + Exact(mass.c, mass.k + free.bit_count())
        assert all(h <= 1 for h in hits)
        assert expected == [d.probability(i) for i in range(1 << n)]
        samples = s.sample_z(512, seed=SEED)
        assert all(expected[x] != E0 for x in samples)
        rows.append(
            {
                "name": name,
                "width": n,
                "source_sha256": sha(gates),
                "full_exact_probabilities": len(expected),
                "samples": len(samples),
                "forbidden_samples": 0,
                "metrics": s.sampling_metrics(),
            }
        )
    o = GHZOracle(128, 1)
    g = [[op, *w] if op != "P8" else ["T", w[0]] for op, *w in o.circuit()]
    s = AffineSampleFrameSimulator(128).run(g)
    samples = s.sample_z(2048, seed=SEED)
    assert all(o.amplitude(x) != E0 for x in samples)
    c = Counter(samples)
    assert abs(c[0] - 1024) < 5 * 512**0.5
    cap = AffineSampleFrameSimulator(3, max_sample_entries=1, max_sample_rows=1).run(
        [["H", 0], ["T", 0], ["H", 0], ["CX", 0, 1]]
    )
    x = cap.sample_z(256, seed=SEED)
    assert not cap.sampling_metrics()["admission"]
    d = DenseExact(3).run([["H", 0], ["T", 0], ["H", 0], ["CX", 0, 1]])
    assert all(d.probability(i) != E0 for i in x)
    assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == source_hash
    return {
        "schema": "apedp.vqc-r4-affine-sampling/v1",
        "source_sha256": source_hash,
        "dense": rows,
        "exact_probability_count": sum(r["full_exact_probabilities"] for r in rows),
        "samples": sum(r["samples"] for r in rows),
        "large_ghz": {
            "width": 128,
            "samples": len(samples),
            "counts": {str(k): v for k, v in c.items()},
            "metrics": s.sampling_metrics(),
        },
        "cap_fallback": {
            "samples": len(x),
            "metrics": cap.sampling_metrics(),
            "all_nonzero_reference_support": True,
        },
        "no_general_quantum_advantage": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    Path(a.output).write_text(json.dumps(run(), indent=2) + "\n")
