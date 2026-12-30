"""Independent exact check of a bounded field-tensor repair receipt."""

from apedp_dyn.omega_field_isotopy_certificate import verify


def verify_repair(observed, receipt, max_edits):
    if receipt.get("status") != "CANDIDATE_REPAIR" or max_edits < 0:
        raise ValueError("not a candidate")
    n = len(observed)
    fixed = [list(r) for r in observed]
    seen = set()
    if len(receipt["edits"]) > max_edits:
        raise ValueError("edit budget")
    for i, j, old, new in receipt["edits"]:
        if (
            not (0 <= i < n and 0 <= j < n and 0 <= new < 1 << n)
            or (i, j) in seen
            or old != observed[i][j]
            or new == old
        ):
            raise ValueError("edit")
        seen.add((i, j))
        fixed[i][j] = new
    result = verify(fixed, receipt["certificate"])
    return {
        "status": "EXACT_REPAIRED_TENSOR_ISOTOPY",
        "basis_pairs": result["basis_pairs"],
        "edit_count": len(seen),
        "tensor": fixed,
    }
