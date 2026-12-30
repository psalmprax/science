"""Equal-budget heuristic comparison of exact single-fault audits across ideal-equivalent schedules."""

import json
import time
from pathlib import Path

from parity_schedule import solve
from signed_schedule import verify
from single_fault_audit import decoder, fault_audit


def run(rows, initial, depth, restarts=20):
    dec = decoder(rows)
    out = []
    seen = set()
    start = time.monotonic()
    for n in range(restarts):
        s = solve(
            rows,
            initial,
            depth,
            3,
            seed=261226 + n,
            randomize=True,
            excluded=[x["schedule"] for x in out],
        )
        if s.get("phase_corrections") != 0:
            continue
        L = s["layers"]
        key = tuple(tuple(sorted(tuple(e) for e in l)) for l in L)
        if key in seen:
            continue
        seen.add(key)
        proof = verify(rows, L, [])
        r = fault_audit(rows, L, dec=dec)
        out.append({"seed": 261226 + n, "schedule": L, "proof": proof, "audit": r})
    print("tested", len(out), "elapsed", round(time.monotonic() - start, 1), flush=True)
    # Prioritize actual logical failure after the declared ideal cleanup; no hidden selection on other channels.
    rank = lambda x: (
        x["audit"]["outcomes"].get("logical_after_ideal_final_cleanup", 0),
        x["audit"]["outcomes"].get("undetected_logical", 0),
        x["audit"]["first_order_failure_coefficient_uniform_interaction_faults"],
    )
    return {"restarts": restarts, "tested": len(out), "selected": min(out, key=rank), "all": out}


if __name__ == "__main__":
    old = json.loads(Path("prior-parity-schedule.json").read_text())
    new = json.loads(Path("parity-schedule.json").read_text())
    L = next(s["layers"] for s in new["schedules"] if s.get("phase_corrections") == 0)
    a = run(old["basis"], old["schedule"]["layers"], 8)
    b = run(new["basis"], L, 7)
    r = {
        "prior": a,
        "new": b,
        "scope": "Same two codes, equal 20 schedule solver attempts, one controlled-Pauli gate fault at a time; min-weight decoder plus separately declared perfect final cleanup, no repeated noisy extraction, hardware or threshold claim",
    }
    Path("fault-schedule-portfolio.json").write_text(json.dumps(r, indent=2) + "\n")
    print({k: v["selected"]["audit"] for k, v in (("prior", a), ("new", b))})
