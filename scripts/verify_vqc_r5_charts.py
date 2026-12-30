"""Independent exact R5 frame/localization challenger and resource refusal."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from apedp_dyn.vqc_batch_verifier import DenseBatchOracle
from apedp_dyn.vqc_exact_oracle import (
    E0,
    DenseExact,
    LinearTailOracle,
    ProductBlocksOracle,
    cyclo_to_exact,
)

SEED = 202701051


def cv(q):
    return cyclo_to_exact(q.coeffs, q.exp)


def rank(v):
    b = {}
    for x in v:
        while x:
            k = x.bit_length() - 1
            if k in b:
                x ^= b[k]
            else:
                b[k] = x
                break
    return len(b)


def triple(p):
    return (int(p.x), int(p.z), int(p.p) % 4)


def product(a, b):
    return (a[0] ^ b[0], a[1] ^ b[1], (a[2] + b[2] + 2 * (a[1] & b[0]).bit_count()) % 4)


def local_verify(s):
    cert = s.localization_certificate()
    if cert is None:
        return False
    combs = []
    mask = 0
    for group in cert:
        f = group["factor_mask"]
        assert not f & mask
        mask |= f
        for c, p in zip(group["measurement_combinations"], group["localized_paulis"]):
            a = (0, 0, 0)
            for q, z in enumerate(s._z):
                if c >> q & 1:
                    a = product(a, triple(z))
            assert a == tuple(p) and not (a[0] | a[1]) & ~f
            combs.append(c)
    assert mask == (1 << s.n) - 1 and len(combs) == rank(combs) == s.n
    return True


def run():
    from axiom_gtc import exact_dormant_chart, exact_multiaxis_chart, exact_nonlinear_chart
    from axiom_gtc.exact_dormant_chart import DormantChartSimulator
    from axiom_gtc.exact_multiaxis_chart import MultiaxisChartSimulator
    from axiom_gtc.exact_nonlinear_chart import NonlinearChartSimulator

    modules = [exact_dormant_chart, exact_multiaxis_chart, exact_nonlinear_chart]
    sources = {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
    }
    engines = [DormantChartSimulator, MultiaxisChartSimulator, NonlinearChartSimulator]
    rng = random.Random(SEED)
    rows = []
    for n in (4, 5, 6):
        for j in range(4):
            gates = [["H", q] for q in range(n)]
            for k in range(34):
                g = rng.choice(
                    ("H", "X", "Y", "S", "SDG", "T", "TDG", "CX", "CZ", "CCZ", "CCX", "SWAP")
                )
                a = 3 if g in ("CCX", "CCZ") else 2 if g in ("CX", "CZ", "SWAP") else 1
                gates.append([g, *rng.sample(range(n), a)])
            o = DenseBatchOracle(DenseExact(n).run(gates))
            q = list(range(1 << n))
            paulis = [(rng.randrange(1 << n), rng.randrange(1 << n)) for _ in range(12)]
            for Engine in engines:
                s = Engine(n, max_support=4096).run(gates)
                assert [cv(a) for a in s.basis_probabilities(q)] == o.basis_probabilities(q)
                assert all(cv(s.pauli_expectation(x, z)) == o.pauli_masks(x, z) for x, z in paulis)
                local = local_verify(s) if hasattr(s, "localization_certificate") else None
                samples = s.sample_z(128, seed=SEED)
                assert all(o.probability(x) != E0 for x in samples)
                rows.append(
                    {
                        "engine": Engine.__name__,
                        "width": n,
                        "case": j,
                        "basis_checks": len(q),
                        "pauli_checks": len(paulis),
                        "localized_certificate_verified": local,
                        "sampling_support_checks": len(samples),
                        "metrics": s.metrics(),
                    }
                )
    large = []
    for n in (24, 48, 96):
        # CNOT prefix is identity on |0...0>; its arbitrary connected
        # presentation hides independent 3q non-Clifford blocks.
        prefix = [["CX", *rng.sample(range(n), 2)] for _ in range(n * 3)]
        blk = [["H", q] for q in range(3)] + [["CCZ", 0, 1, 2]] + [["H", q] for q in range(3)]
        base = ProductBlocksOracle([(3, blk)] * (n // 3))
        tail = [["CX", q, q + 1] for q in range(n - 1)]
        gates = prefix + base.circuit() + tail
        o = LinearTailOracle(base, tail)
        s = NonlinearChartSimulator(
            n, max_support=16, max_total_support=16 * n, max_steps=10000
        ).run(gates)
        local = local_verify(s)
        valid = [x for x in range(8) if DenseExact(3).run(blk).amplitude(x) != E0]
        q = []
        for _ in range(12):
            x = sum(rng.choice(valid) << (3 * k) for k in range(n // 3))
            for _, a, b in tail:
                if x >> a & 1:
                    x ^= 1 << b
            q.append(x)
        assert all(o.amplitude(x) != E0 for x in q)
        assert [cv(a) for a in s.basis_probabilities(q)] == [
            o.amplitude(x) * o.amplitude(x).conj() for x in q
        ]
        ps = [[(j, rng.choice(("X", "Y", "Z"))) for j in rng.sample(range(n), 6)] for _ in range(6)]
        for p in ps:
            x = sum(1 << j for j, v in p if v in ("X", "Y"))
            z = sum(1 << j for j, v in p if v in ("Z", "Y"))
            assert cv(s.pauli_expectation(x, z)) == o.pauli(p)
        words = s.sample_z(128, seed=SEED)
        assert all(o.amplitude(x) != E0 for x in words)
        large.append(
            {
                "width": n,
                "nonzero_basis_checks": len(q),
                "pauli_checks": len(ps),
                "localization_certificate_verified": local,
                "sampling_support_checks": len(words),
                "metrics": s.metrics(),
                "localization_metrics": s.localization_metrics(),
            }
        )
    cap = MultiaxisChartSimulator(4, max_localization_rows=1).run(
        [["H", 0], ["T", 0], ["H", 0], ["CX", 0, 1]]
    )
    ref = DenseBatchOracle(DenseExact(4).run([["H", 0], ["T", 0], ["H", 0], ["CX", 0, 1]]))
    assert [cv(v) for v in cap.basis_probabilities(list(range(16)))] == ref.basis_probabilities(
        range(16)
    )
    assert cap.localization_metrics()["admission"] == False
    assert sources == {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
    }
    return {
        "schema": "apedp.vqc-r5-charts/v1",
        "source_sha256": sources,
        "small": rows,
        "large": large,
        "row_cap_fallback_exact": True,
        "no_general_quantum_advantage": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(), indent=2) + "\n")
