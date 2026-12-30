"""Independent exact component-table readout and bounded fallback tests."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from apedp_dyn.vqc_exact_oracle import E0, E1, DenseExact, ProductBlocksOracle, cyclo_to_exact
from scripts.verify_vqc_adaptive import cases, primitive


def convert(c):
    return cyclo_to_exact(c.coeffs, c.exp)


def verify_tables(s, o):
    tables = s.component_tables()
    if tables is None:
        return None
    allw = set()
    entries = 0
    for rows, vals in tables:
        if allw.intersection(rows):
            raise ArithmeticError("overlapping measurement components")
        allw.update(rows)
        a = o.marginal(list(rows))
        b = [convert(v) for v in vals]
        if a != b:
            raise ArithmeticError(f"component marginal mismatch rows {rows}")
        if sum((x for x in b), E0) != E1:
            raise ArithmeticError("component norm")
        entries += len(vals)
    if allw != set(range(o.n)):
        raise ArithmeticError("incomplete measurement partition")
    return entries


def run():
    from axiom_gtc import exact_component_readout as module
    from axiom_gtc import exact_frame_simulator as frame
    from axiom_gtc.exact_component_readout import ComponentFrameSimulator

    src = {
        str(x.__name__): hashlib.sha256(Path(x.__file__).read_bytes()).hexdigest()
        for x in (module, frame)
    }
    small = []
    for name, n, gates, o, kind, cap in cases():
        if n > 8:
            continue
        s = ComponentFrameSimulator(n, max_support=4096).run(primitive(gates))
        entries = verify_tables(s, o)
        if entries is None:
            raise ArithmeticError("small default table unexpectedly inadmissible")
        for i in range(1 << n):
            a = o.amplitude(i)
            b = convert(s.basis_probability(i))
            if a * a.conj() != b:
                raise ArithmeticError(f"component full basis mismatch {name} {i}")
        small.append(
            {
                "name": name,
                "width": n,
                "basis_count": 1 << n,
                "verified_table_entries": entries,
                "readout": s.readout_metrics(),
            }
        )
    large = []
    for name, block in [
        ("phase-bell", [["H", 0], ["T", 0], ["CX", 0, 1]]),
        ("biased-bell", [["H", 0], ["T", 0], ["H", 0], ["CX", 0, 1]]),
    ]:
        o = ProductBlocksOracle([(2, block)] * 64)
        s = ComponentFrameSimulator(128, max_support=256, max_total_support=512).run(o.circuit())
        entries = verify_tables(s, o)
        if entries is None:
            raise ArithmeticError("expected bounded pair tables")
        queries = [0, (1 << 128) - 1, 1, 3, sum(3 << (2 * q) for q in range(0, 64, 2))]
        for i in queries:
            a = o.amplitude(i)
            if a * a.conj() != convert(s.basis_probability(i)):
                raise ArithmeticError("large basis")
        p0 = o.marginal([0, 1])[3].complex().real
        words = s.sample_z(2048, seed=20261230)
        counts = [0] * 64
        for word in words:
            for j in range(64):
                x = (word >> (2 * j)) & 3
                if x not in (0, 3):
                    raise ArithmeticError("forbidden parity")
                counts[j] += x == 3
        sigma = math.sqrt(len(words) * p0 * (1 - p0))
        worst = max(abs(x - len(words) * p0) / sigma for x in counts)
        if worst > 5:
            raise ArithmeticError("large component sampling gross mismatch")
        if verify_tables(s, o) != entries:
            raise ArithmeticError("table cache instability")
        large.append(
            {
                "name": name,
                "width": 128,
                "basis_queries": len(queries),
                "table_entries": entries,
                "readout": s.readout_metrics(),
                "factor_metrics": s.metrics(),
                "sample_count": len(words),
                "max_per_pair_absolute_standard_deviations": worst,
                "odd_parity_samples": 0,
            }
        )
    # Explicit cap must not approximate or fabricate an answer.
    gates = [["H", 0], ["T", 0], ["CX", 0, 1]]
    o = DenseExact(2).run(gates)
    s = ComponentFrameSimulator(2, max_readout_component=1).run(gates)
    if s.component_tables() is not None:
        raise ArithmeticError("readout width limit ignored")
    if s.readout_metrics()["admission"]:
        raise ArithmeticError("fallback status")
    for i in range(4):
        a = o.amplitude(i)
        if convert(s.basis_probability(i)) != a * a.conj():
            raise ArithmeticError("fallback mismatch")
    s = ComponentFrameSimulator(2).run(gates)
    old = s.component_tables()
    s.gate("X", 1)
    o.apply(["X", 1])
    if s.component_tables() == old or verify_tables(s, o) is None:
        raise ArithmeticError("stale table cache")
    # Changed source/phase identity is bound and separately replayable.
    if src != {
        str(x.__name__): hashlib.sha256(Path(x.__file__).read_bytes()).hexdigest()
        for x in (module, frame)
    }:
        raise ValueError("component source changed")
    return {
        "status": "INDEPENDENT_EXACT_COMPONENT_TABLE_AND_FALLBACK",
        "backend_source_sha256": src,
        "small_rows": small,
        "small_basis_count": sum(x["basis_count"] for x in small),
        "small_table_entries": sum(x["verified_table_entries"] for x in small),
        "large_structured": large,
        "width_cap_sequential_fallback_exact": True,
        "cache_invalidated_after_gate": True,
        "quantum_advantage_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).write_text(json.dumps(run(), indent=2, sort_keys=True) + "\n")
