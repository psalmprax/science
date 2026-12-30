"""Re-optimize the original 96-support orientation for a matched circuit baseline."""

import json
from pathlib import Path

from balanced_checks import edge_coloring, select_basis
from parity_schedule import solve
from signed_schedule import verify

if __name__ == "__main__":
    x = json.loads(Path("orient-receipt.json").read_text())["selected"]
    rows, cert = select_basis(x["stabilizers"])
    L = edge_coloring(rows)
    s = solve(rows, L, len(L), 25)
    v = verify(rows, s["layers"], s["phase_pairs"])
    Path("prior-parity-schedule.json").write_text(
        json.dumps(
            {"basis": rows, "basis_certificate": cert, "schedule": s, "signed_verify": v}, indent=2
        )
        + "\n"
    )
