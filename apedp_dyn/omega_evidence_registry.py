"""Exact structural reuse of arithmetic certificates with per-interface receipts.

Hashes are useful provenance IDs but are never the equality proof. A verified
certificate is scoped to the complete immutable tensor, not a wire layout or
the semantics of its surrounding quantum block.
"""

from apedp_dyn.omega_field_isotopy_certificate import verify


class FieldEvidence:
    def __init__(self):
        self._verified = {}
        self.basis_checks = 0
        self.hits = 0

    def certify(self, T, discover):
        key = tuple(tuple(r) for r in T)
        if key in self._verified:
            self.hits += 1
            # Return immutable data only: callers cannot mutate trusted receipt.
            c, p = self._verified[key]
            return {
                "certificate": {k: list(v) if isinstance(v, tuple) else v for k, v in c.items()},
                "proof": dict(p),
                "reused": True,
            }
        c = discover(T)
        p = verify(T, c)
        self.basis_checks += p["basis_pairs"]
        self._verified[key] = (
            {k: tuple(v) if isinstance(v, list) else v for k, v in c.items()},
            dict(p),
        )
        return {
            "certificate": {k: list(v) if isinstance(v, list) else v for k, v in c.items()},
            "proof": dict(p),
            "reused": False,
        }
