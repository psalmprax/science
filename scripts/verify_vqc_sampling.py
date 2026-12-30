"""Independent exact-probability and finite sampling/rollback control."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from apedp_dyn.vqc_exact_oracle import DenseExact, cyclo_sqrt_den_to_exact, cyclo_to_exact


def run():
    from axiom_gtc.exact_frame_simulator import ExactFrameSimulator, FactoredFrameSimulator

    gates = [["H", 0], ["CX", 0, 1], ["H", 2], ["T", 2], ["H", 2], ["CCX", 0, 1, 2]]
    ref = DenseExact(3).run(gates)
    p = [ref.probability(x) for x in range(8)]
    rows = []
    for cls in (ExactFrameSimulator, FactoredFrameSimulator):
        s = cls(3, max_support=512)
        s.run(gates)
        vals = []
        for i in range(8):
            got = s.basis_probability(i)
            v = cyclo_to_exact(got.coeffs, got.exp)
            if v != p[i]:
                raise ArithmeticError("conditional test probability mismatch")
            vals.append(v.as_json())
        samples = s.sample_z(2048, seed=20261230)
        count = Counter(samples)
        # Exact zeros survive every draw; branch-conditioned Born probabilities
        # are checked with a deliberately conservative five-sigma bound, not
        # an exact random distribution proof.
        if any(count[i] and p[i].complex().real == 0 for i in range(8)):
            raise ArithmeticError("sampled forbidden branch")
        summaries = []
        for x in (0, 1):
            allowed = [i for i in range(8) if i & 1 == x]
            total = sum(count[i] for i in allowed)
            exact_total = sum((p[i].complex().real for i in allowed), 0)
            target = sum(p[i].complex().real for i in allowed if i >> 2 & 1) / exact_total
            observed = sum(count[i] for i in allowed if i >> 2 & 1)
            sigma = math.sqrt(max(target * (1 - target) * total, 1e-12))
            error = abs(observed - target * total) / sigma
            if error > 5:
                raise ArithmeticError("conditional sampling gross mismatch")
            summaries.append(
                {
                    "condition_q0": x,
                    "count": total,
                    "q2_one": observed,
                    "exact_conditional_p_numeric": target,
                    "absolute_standard_deviations": error,
                }
            )
        rollback = []
        for op, pre, n in ((["T", 0], [["H", 0]], 1), (["CCX", 0, 1, 2], [["H", 0], ["H", 1]], 3)):
            # Use explicit support1 budget and verify failed mutation is atomic.
            b = cls(n, max_support=1)
            b.run(pre)
            before = b.metrics().copy()
            before_probs = [b.basis_probability(i).json() for i in range(1 << n)]
            try:
                b.gate(*op)
            except ValueError as exc:
                if "budget exceeded" not in str(exc):
                    raise
                if before != b.metrics() or before_probs != [
                    b.basis_probability(i).json() for i in range(1 << n)
                ]:
                    raise ArithmeticError("resource-limit rollback mutated state")
                rollback.append({"gate": op, "message": str(exc), "atomic": True})
            else:
                raise ArithmeticError("expected hard cap rejection")
        rows.append(
            {
                "backend": cls.__name__,
                "basis_probabilities_exact": vals,
                "samples": len(samples),
                "histogram": dict(sorted(count.items())),
                "conditional_panels": summaries,
                "hard_cap_rollback": rollback,
            }
        )
    from scientia_x.quantum_path_discovery import ResourceLimit, compile_circuit

    obj = compile_circuit(3, gates)
    srows = []
    for wires in ([0, 1, 2], [2, 0], [1, 0]):
        exact = ref.marginal(wires)
        for i, v in enumerate(exact):
            got = obj.marginal({q: (i >> j) & 1 for j, q in enumerate(wires)})
            if cyclo_sqrt_den_to_exact(got.numerator, got.hadamards) != v:
                raise ArithmeticError("SCI marginal")
        samples = obj.sample(2048, wires, seed=20261230)
        count = Counter(samples["labels"])
        worst = 0
        for i, v in enumerate(exact):
            prob = v.complex().real
            if prob == 0:
                if count[i]:
                    raise ArithmeticError("SCI sampled forbidden outcome")
            elif prob == 1:
                if count[i] != 2048:
                    raise ArithmeticError("SCI missing deterministic outcome")
            else:
                z = abs(count[i] - 2048 * prob) / math.sqrt(2048 * prob * (1 - prob))
                worst = max(worst, z)
                if z > 5:
                    raise ArithmeticError("SCI sampling gross mismatch")
        if not samples["exact_conditionals"]:
            raise ArithmeticError("SCI sampling semantics")
        srows.append(
            {
                "wires": wires,
                "exact_marginals": [x.as_json() for x in exact],
                "histogram": dict(sorted(count.items())),
                "max_absolute_standard_deviations": worst,
                "stats": samples["stats"],
            }
        )
    try:
        obj.sample(1, [0, 1, 2], query_limit=0)
    except ResourceLimit as exc:
        sample_cap = str(exc)
    else:
        raise ArithmeticError("SCI query cap did not stop")
    return {
        "status": "INDEPENDENT_CONDITIONAL_SAMPLING_AND_ATOMIC_CAP_CONTROLS",
        "circuit": gates,
        "rows": rows,
        "scientia_sampling": srows,
        "scientia_query_cap_rejected": sample_cap,
        "seed": 20261230,
        "statistical_scope": "finite seeded conditional checks within conservative 5-sigma thresholds; exact probability oracle separate",
        "general_quantum_advantage_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).write_text(json.dumps(run(), indent=2, sort_keys=True) + "\n")
