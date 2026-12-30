"""Independent exact candidate validation and syndrome-schedule comparison of higher-order winner."""

import json
from fractions import Fraction
from pathlib import Path

from balanced_checks import edge_coloring, select_basis
from direct_fault_verify import verify as direct_verify
from flag_fault_audit import audit
from grassl_verify import exact_tail
from optimize_fault_schedule import run
from parity_schedule import solve
from signed_schedule import verify


def main():
    old = json.loads(Path("second-independent.json").read_text())["selected"]
    new = json.loads(Path("higher-order-orients.json").read_text())["selected"]
    g = new["stabilizers"]
    previous = old["stabilizers"]
    out = []
    for p, q in [
        (Fraction(1, 1000), Fraction(1, 10000)),
        (Fraction(1, 10000), Fraction(1, 100000)),
        (Fraction(1, 100), Fraction(1, 1000)),
        (Fraction(1, 1000), Fraction(1, 1000)),
        (Fraction(1, 10000), Fraction(1, 1000)),
    ]:
        probs = ((1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q)
        a = exact_tail(probs, previous)
        b = exact_tail(probs, g)
        out.append(
            {
                "px": float(p),
                "pz": float(q),
                "previous": a,
                "candidate": b,
                "guaranteed_previous_over_new": a["failure_lower"] / b["failure_upper"],
            }
        )
        print(
            p,
            q,
            "ratio",
            out[-1]["guaranteed_previous_over_new"],
            "upper",
            b["failure_upper"],
            flush=True,
        )
    rows, cert = select_basis(g)
    L = edge_coloring(rows)
    s = solve(rows, L, len(L), 20)
    proof = verify(rows, s["layers"], s["phase_pairs"])
    assert not s["phase_pairs"]
    portfolio = run(rows, s["layers"], len(L), 20)
    selected = portfolio["selected"]["schedule"]
    flag = audit(rows, selected, False)
    flagged = audit(rows, selected, True)
    direct = direct_verify(rows, selected)
    result = {
        "selected": new,
        "previous": old,
        "independent": out,
        "basis": rows,
        "basis_certificate": cert,
        "parity_schedule": s,
        "signed_proof": proof,
        "fault_portfolio": portfolio,
        "optimal_gate_faults": flag,
        "optimal_flagged_faults": flagged,
        "independent_direct_faults": direct,
    }
    Path("higher-order-independent.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "candidate schedule",
        len(L),
        cert,
        "faults",
        flag,
        "flagged",
        flagged,
        "direct",
        direct,
        flush=True,
    )


if __name__ == "__main__":
    main()
