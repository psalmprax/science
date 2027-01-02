"""Exhaustive truth-table checks for the local R9 Boolean identities.
Not a Lean kernel receipt or a proof of global circuit width.
"""

from collections.abc import Callable
from itertools import product


def certify() -> dict[str, object]:
    checks: dict[str, tuple[int, Callable[..., bool]]] = {
        "clean_control": (1, lambda x: (x ^ 0) == x),
        "equal_swap": (1, lambda x: (x ^ x) == 0),
        "guarded_cleanup": (2, lambda g, x: (x ^ (g & x)) == (x & (1 ^ g))),
        "dirty_measurement_phase": (3, lambda m, z, f: (m & (z ^ f)) == ((m & z) ^ (m & f))),
        "forward_reverse": (2, lambda x, y: ((x ^ y) ^ y) == x),
    }
    receipt = {}
    for name, (n, f) in checks.items():
        vals = list(product((0, 1), repeat=n))
        if not all(f(*x) for x in vals):
            raise ValueError(name)
        receipt[name] = len(vals)
    return {
        "status": "EXHAUSTIVE_LOCAL_BOOLEAN_IDENTITIES",
        "checks": receipt,
        "assignments": sum(receipt.values()),
        "lean_kernel_checked": False,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(certify(), indent=2))
