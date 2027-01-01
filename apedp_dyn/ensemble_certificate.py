"""Independent numerical verifier of pure-ensemble claims.

Computes each Helstrom measurement from density-projector differences,
rather than using the generator's overlap contraction. Not a formal proof
of generic higher-dimensional optimality.
"""

import numpy as np


def verify_ensembles(rho: np.ndarray, sigma: np.ndarray, A: np.ndarray, B: np.ndarray, *, tol: float = 1e-9) -> dict[str, str | float]:
    def ensemble(X: np.ndarray, target: np.ndarray) -> tuple[list[tuple[float, np.ndarray]], float]:
        terms: list[tuple[float, np.ndarray]] = []
        for x in X.T:
            p = float(np.vdot(x, x).real)
            if p <= 0:
                raise ValueError("zero probability vector")
            terms.append((p, np.outer(x, x.conj()) / p))
        recon = sum(p * P for p, P in terms)
        err = float(np.linalg.norm(recon - target))
        if err > tol or abs(sum(p for p, P in terms) - 1) > tol:
            raise ValueError("failed ensemble reconstruction")
        return terms, err

    a, da = ensemble(A, rho)
    b, db = ensemble(B, sigma)
    success = 0.0
    distance = 0.0
    for p, P in a:
        for q, Q in b:
            w, u = np.linalg.eigh(P - Q)
            plus = u[:, w > tol]
            M = plus @ plus.conj().T
            identity = np.eye(P.shape[0])
            s = float((np.trace(M @ P) + np.trace((identity - M) @ Q)).real / 2)
            success += p * q * s
            distance += p * q * sum(abs(w)) / 2
    bound = float(np.sqrt(max(0, 1 - np.trace(rho @ sigma).real)))
    if distance > bound + tol or abs(success - (1 + distance) / 2) > tol:
        raise ValueError("measurement certificate failure")
    return {
        "status": "NUMERICALLY_VERIFIED",
        "reconstruction_error": max(da, db),
        "distance": float(distance),
        "helstrom_success": float(success),
        "upper_bound": bound,
        "gap": bound - float(distance),
    }
