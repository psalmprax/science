"""Independent exact completion certificate. Does not import discovery code."""

from collections.abc import Sequence
from typing import TypedDict

from apedp_dyn.omega_field_isotopy_certificate import FieldIsotopy, apply, product, verify


class CompletionReceipt(TypedDict):
    status: str
    certificate: FieldIsotopy
    edits: Sequence[Sequence[int]]


def verify_completion(
    observations: Sequence[Sequence[int | None]], receipt: CompletionReceipt, max_edits: int
) -> dict[str, object]:
    if receipt.get("status") != "CANDIDATE_COMPLETION" or max_edits < 0:
        raise ValueError("not an admitted candidate")
    n = len(observations)
    if n not in (12, 24) or any(
        len(r) != n
        or any(v is not None and (not isinstance(v, int) or not 0 <= v < 1 << n) for v in r)
        for r in observations
    ):
        raise ValueError("observations")
    c = receipt["certificate"]
    p = c["polynomial"]
    predicted = [
        [apply(c["poly_to_out"], product(a, b, p)) for b in c["right_to_poly"]]
        for a in c["left_to_poly"]
    ]
    result = verify(predicted, c)
    edits = [
        (i, j, observations[i][j], predicted[i][j])
        for i in range(n)
        for j in range(n)
        if observations[i][j] is not None and observations[i][j] != predicted[i][j]
    ]
    if edits != [tuple(x) for x in receipt["edits"]] or len(edits) > max_edits:
        raise ValueError("observed residual")
    return {
        "status": "EXACT_FIELD_COMPLETION",
        "tensor": predicted,
        "basis_pairs": result["basis_pairs"],
        "observed_edits": len(edits),
        "erased_entries": sum(v is None for r in observations for v in r),
    }
