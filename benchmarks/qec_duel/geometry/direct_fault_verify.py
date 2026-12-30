"""Independent forward signed-Pauli replay for each single controlled-gate fault."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from flag_fault_audit import audit
from grassl_verify import anti, quotient
from signed_schedule import elementary, transform

M = (1 << 15) - 1


def verify(rows, layers):
    ops = [(i, q, elementary(rows[i], 15 + i, q)) for L in layers for i, q in L]
    rep = quotient(rows)
    groups = defaultdict(Counter)
    obs_groups = defaultdict(Counter)
    for j, (i, q, _) in enumerate(ops):
        a = 15 + i
        for label in range(1, 16):
            x = ((label & 1) << a) | (((label >> 1) & 1) << q)
            z = (((label >> 2) & 1) << a) | (((label >> 3) & 1) << q)
            v = (x, z, 0)
            for _, __, gates in ops[j + 1 :]:
                for gate in gates:
                    v = transform(v, gate)
            x, z, _ = v
            obs = (z >> 15) & 4095
            data = (x & M) | ((z & M) << 15)
            syn = sum(anti(data, g) << i for i, g in enumerate(rows))
            c = rep(data)
            groups[obs, syn][c] += 1
            obs_groups[obs][c] += 1

    def fail(gs, zero):
        return sum(
            sum(cs.values()) - (cs[0] if k == zero else max(cs.values())) for k, cs in gs.items()
        )

    direct = {
        "patterns": len(ops) * 15,
        "fail_with_final": fail(groups, (0, 0)),
        "fail_observed_only": fail(obs_groups, 0),
    }
    ref = audit(rows, layers, False)
    assert direct["patterns"] == ref["single_fault_patterns"]
    assert direct["fail_with_final"] == ref["optimal_logical_failures_with_ideal_final_syndrome"]
    assert direct["fail_observed_only"] == ref["optimal_failures_observed_only"]
    return direct


if __name__ == "__main__":
    d = json.loads(Path("fault-schedule-portfolio.json").read_text())
    o = json.loads(Path("prior-parity-schedule.json").read_text())
    n = json.loads(Path("parity-schedule.json").read_text())
    out = {}
    for k, r in [("prior", o["basis"]), ("new", n["basis"])]:
        out[k] = verify(r, d[k]["selected"]["schedule"])
    print(out)
    Path("direct-fault-verify.json").write_text(json.dumps(out, indent=2) + "\n")
