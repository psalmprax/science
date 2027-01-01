"""Exact structural reuse of arithmetic certificates with per-interface receipts.

Hashes are useful provenance IDs but are never the equality proof. A verified
certificate is scoped to the complete immutable tensor, not a wire layout or
the semantics of its surrounding quantum block.
"""

from collections.abc import Callable, Sequence

from apedp_dyn.omega_field_isotopy_certificate import FieldIsotopy, IsotopyReceipt, Tensor, verify


def _copy_certificate(c: FieldIsotopy, *, immutable: bool = False) -> FieldIsotopy:
    def copy_values(values: Sequence[int]) -> Sequence[int]:
        return tuple(values) if immutable else list(values)

    result = c.copy()
    result["left_to_poly"] = copy_values(c["left_to_poly"])
    result["right_to_poly"] = copy_values(c["right_to_poly"])
    result["poly_to_out"] = copy_values(c["poly_to_out"])
    return result


class FieldEvidence:
    def __init__(self) -> None:
        self._verified: dict[tuple[tuple[int, ...], ...], tuple[FieldIsotopy, IsotopyReceipt]] = {}
        self.basis_checks = 0
        self.hits = 0

    def certify(self, T: Tensor, discover: Callable[[Tensor], FieldIsotopy]) -> dict[str, object]:
        key = tuple(tuple(r) for r in T)
        if key in self._verified:
            self.hits += 1
            # Return immutable data only: callers cannot mutate trusted receipt.
            c, p = self._verified[key]
            return {
                "certificate": _copy_certificate(c),
                "proof": dict(p),
                "reused": True,
            }
        c = discover(T)
        p = verify(T, c)
        self.basis_checks += p["basis_pairs"]
        self._verified[key] = (
            _copy_certificate(c, immutable=True),
            p.copy(),
        )
        return {
            "certificate": _copy_certificate(c),
            "proof": dict(p),
            "reused": False,
        }
