"""Audit-only APEDP Gaussian pair discrimination readiness; not a promotion gate."""

import math
import random
from fractions import Fraction
from itertools import combinations, pairwise


def pair_diagnostic(delta, sd, repeats, *, rho=None, offset_sd=0, free_offset=False):
    """Gaussian common-covariance simple-pair upper bound on composite minimax accuracy."""
    n = len(delta)
    if not 1 <= n <= 32 or len(sd) != n or len(repeats) != n:
        raise ValueError("one to 32 aligned locations required")
    if rho is None:
        rho = [0] * n
    if len(rho) != n or not all(
        type(v) in (float, int, Fraction) and math.isfinite(v)
        for v in [*delta, *sd, *rho, offset_sd]
    ):
        raise ValueError("finite numeric inputs required")
    if (
        any(v <= 0 for v in sd)
        or any(not 0 <= v <= 1 for v in rho)
        or any(type(v) is not int or v < 1 or v > 100000 for v in repeats)
    ):
        raise ValueError("positive noise/repeat counts and rho in [0,1] required")
    if type(free_offset) is not bool or offset_sd < 0 or (free_offset and offset_sd):
        raise ValueError("pick a fixed, random, or unrestricted common offset model")
    variance = [s * s * (r + (1 - r) / k) for s, r, k in zip(sd, rho, repeats, strict=True)]
    if not all(math.isfinite(v) and v > 0 for v in variance):
        raise ValueError("variance out of floating-point range")
    w = [1 / v for v in variance]
    W = math.fsum(w)
    mu = math.fsum(a * b for a, b in zip(w, delta, strict=True)) / W
    center = math.fsum(a * (b - mu) ** 2 for a, b in zip(w, delta, strict=True))
    # Weighted orthogonal sum; avoids subtracting two nearly equal quadratic terms.
    d2 = center if free_offset else center + W * mu * mu / (1 + offset_sd**2 * W)
    if not math.isfinite(d2):
        raise ValueError("distance out of floating-point range")
    return d2, 0.5 * (1 + math.erf(math.sqrt(d2) / math.sqrt(8)))


def best_unit_budget(delta, sd, budget, *, allocation_cap=100000, **kw):
    """Argmax bound over all positive integer allocations of exactly budget unit-cost repeats."""
    n = len(delta)
    if type(budget) is not int or not n <= budget <= 100000 or n < 1:
        raise ValueError("invalid budget")
    if type(allocation_cap) is not int or not 1 <= allocation_cap <= 100000:
        raise ValueError("invalid allocation cap")
    count = math.comb(budget - 1, n - 1)
    if count > allocation_cap:
        raise OverflowError("allocation enumeration limit exceeded")
    best = None
    for cuts in combinations(range(1, budget), n - 1):
        p = (0, *cuts, budget)
        r = tuple(b - a for a, b in pairwise(p))
        d2, pair_cap = pair_diagnostic(delta, sd, r, **kw)
        item = (d2, tuple(-v for v in r), pair_cap, r)
        if best is None or item > best:
            best = item
    return best[3], best[0], best[2], count


def balanced_necessary(delta, sd, target, *, max_per_location=100000, **kw):
    """First equal-repeat count not ruled out for this feasible pair, or None."""
    if (
        not 0.5 < target < 1
        or type(max_per_location) is not int
        or not 1 <= max_per_location <= 100000
    ):
        raise ValueError("invalid target/search range")
    n = len(delta)
    if pair_diagnostic(delta, sd, [max_per_location] * n, **kw)[1] < target:
        return None
    lo, hi = 0, max_per_location
    while hi - lo > 1:
        v = (hi + lo) // 2
        if pair_diagnostic(delta, sd, [v] * n, **kw)[1] >= target:
            hi = v
        else:
            lo = v
    return hi


def checks():
    assert pair_diagnostic([1, 1], [1, 1], [1, 1], free_offset=True) == (0, 0.5)
    d, _ = pair_diagnostic([1, 1], [1, 1], [1, 1], offset_sd=1)
    assert math.isclose(d, 2 / 3)
    assert pair_diagnostic([1, -1], [1, 1], [2, 2], offset_sd=2) == (
        4,
        pair_diagnostic([1, -1], [1, 1], [2, 2])[1],
    )
    assert pair_diagnostic([1, -1], [1, 1], [9, 9], rho=[1, 1]) == pair_diagnostic(
        [1, -1], [1, 1], [1, 1]
    )
    assert best_unit_budget([2, 1], [1, 1], 5)[0] == (4, 1)
    assert math.isclose(pair_diagnostic([2, 1], [1, 2], [3, 4])[0], 13)
    for f, exc in [
        (lambda: pair_diagnostic([1], [1], [], rho=[0]), ValueError),
        (lambda: pair_diagnostic([1], [0], [1]), ValueError),
        (lambda: pair_diagnostic([1], [1], [True]), ValueError),
        (lambda: pair_diagnostic([1], [1], [1], rho=[1.1]), ValueError),
        (lambda: pair_diagnostic([1], [1], [1], offset_sd=1, free_offset=True), ValueError),
        (lambda: best_unit_budget([1] * 6, [1] * 6, 30, allocation_cap=10), OverflowError),
    ]:
        try:
            f()
        except exc:
            pass
        else:
            raise AssertionError("guard didn't reject input")


if __name__ == "__main__":
    checks()
    print("diagnostic positive and guard controls passed")
    x = [77.6, 114.9, 141.1, 536.8, 593.1, 760.0]
    A, k = 528.3166271610114, 0.00024963315615397666
    B, h = 284.6969436649114, 0.00046144123709195554
    d = [A * k * z / (1 + k * z) + B * math.expm1(-h * z) for z in x]
    print("witness RSS", math.fsum(t * t for t in d))
    hsd = [0.10] * 3 + [0.15] * 3  # assumed, not estimated
    for label, sd, extra in [
        ("iid", [0.10] * 6, {}),
        ("hetero", hsd, {}),
        ("iid random offset", [0.10] * 6, {"offset_sd": 0.05}),
        ("iid free offset", [0.10] * 6, {"free_offset": True}),
        ("hetero+correlated+offset", hsd, {"rho": [0.2] * 6, "offset_sd": 0.05}),
    ]:
        print(
            label,
            "caps 1,5,20,limit",
            [pair_diagnostic(d, sd, [r] * 6, **extra)[1] for r in (1, 5, 20, 100000)],
            "first balanced @80%",
            balanced_necessary(d, sd, 0.8, **extra),
        )
        print("budget 12 optimum", best_unit_budget(d, sd, 12, **extra))
    asymptote_sd = [s * math.sqrt(0.2) for s in hsd]
    print(
        "exact-model correlated repeat-limit cap",
        pair_diagnostic(d, asymptote_sd, [1] * 6, offset_sd=0.05)[1],
    )
    print("budget 18 IID optimum", best_unit_budget(d, [0.1] * 6, 18))
    # For iid known offset, objective grows linearly per repeat; all extra
    # reads to largest squared standardized separation maximize this witness.
    j = max(range(len(d)), key=lambda i: abs(d[i]))
    for B in (24, 25):
        r = [1] * 6
        r[j] += B - 6
        print("budget", B, "closed-form iid best", r, pair_diagnostic(d, [0.1] * 6, r))
    rnd = random.Random(301728)
    for _ in range(60):
        n = 5
        dd = [rnd.uniform(-2, 2) for _ in range(n)]
        ss = [rnd.uniform(0.1, 0.5) for _ in range(n)]
        rr = [rnd.randrange(1, 10) for _ in range(n)]
        cc = [rnd.uniform(0, 0.8) for _ in range(n)]
        tau = rnd.uniform(0, 0.5)
        cov = [
            [
                tau * tau + (ss[i] ** 2 * (cc[i] + (1 - cc[i]) / rr[i]) if j == i else 0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        M = [[*r, v] for r, v in zip(cov, dd, strict=True)]
        for k in range(n):
            p = max(range(k, n), key=lambda j: abs(M[j][k]))
            M[k], M[p] = M[p], M[k]
            z = M[k][k]
            M[k] = [v / z for v in M[k]]
            for j in range(n):
                if j != k:
                    z = M[j][k]
                    M[j] = [u - z * v for u, v in zip(M[j], M[k], strict=True)]
        expected = math.fsum(a * b[-1] for a, b in zip(dd, M, strict=True))
        assert math.isclose(
            pair_diagnostic(dd, ss, rr, rho=cc, offset_sd=tau)[0], expected, rel_tol=1e-12
        )
    print("60 independent full covariance matrix solves match")
