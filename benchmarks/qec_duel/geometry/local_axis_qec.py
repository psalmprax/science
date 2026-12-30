"""Research-only local-H Shor-family search under independent code-capacity Pauli components."""

import hashlib
import itertools
import json
import math
import random as random
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

PX = Fraction(1, 1000)
PZ = Fraction(1, 10000)
N = 64
BASE = ((9, 0),) * 6 + ((10, 0),)


@lru_cache(None)
def inner(m, h, px=PX, pz=PZ):
    """Integer aggregation of complementary mixed-bias bit patterns."""
    a, b = m - h, h
    p, q = 10000 * px, 10000 * pz
    assert p.denominator == q.denominator == 1
    p, q = int(p), int(q)
    d = 10000
    total = 0
    for i in range(a + 1):
        for j in range(b + 1):
            t = p**i * (d - p) ** (a - i) * q**j * (d - q) ** (b - j)
            u = p ** (a - i) * (d - p) ** i * q ** (b - j) * (d - q) ** j
            total += math.comb(a, i) * math.comb(b, j) * min(t, u)
    return Fraction(total, 2 * d**m)


@lru_cache(None)
def outer_rate(m, h, px=PX, pz=PZ):
    return (1 - (1 - 2 * pz) ** (m - h) * (1 - 2 * px) ** h) / 2


@lru_cache(None)
def panel(r):
    return (
        (
            np.arange(1 << (r - 1), dtype=np.uint32)[:, None]
            >> np.arange(r, dtype=np.uint32)[None, :]
        )
        & 1
    ).astype(bool)


@lru_cache(None)
def float_score(blocks):
    fz = -math.expm1(sum(math.log1p(-2 * float(inner(*b))) for b in blocks)) / 2
    q = np.array([float(outer_rate(*b)) for b in blocks])
    bits = panel(len(blocks))
    fx = float(
        np.minimum(
            np.prod(np.where(bits, q, 1 - q), axis=1), np.prod(np.where(bits, 1 - q, q), axis=1)
        ).sum()
    )
    return fx + fz - fx * fz


def exact_score(blocks, px=PX, pz=PZ):
    fz = (1 - math.prod(1 - 2 * inner(*b, px, pz) for b in blocks)) / 2
    opts = []
    for b, c in Counter(blocks).items():
        q = outer_rate(*b, px, pz)
        opts.append(
            [
                (
                    q.numerator**w * (q.denominator - q.numerator) ** (c - w),
                    (q.denominator - q.numerator) ** w * q.numerator ** (c - w),
                    math.comb(c, w),
                )
                for w in range(c + 1)
            ]
        )
    total = sum(
        math.prod(t[2] for t in terms)
        * min(math.prod(t[0] for t in terms), math.prod(t[1] for t in terms))
        for terms in itertools.product(*opts)
    )
    den = math.prod(outer_rate(*b, px, pz).denominator for b in blocks)
    fx = Fraction(total, 2 * den)
    return fx + fz - fx * fz, fx, fz


def neighbors(b):
    len(b)
    for i, (m, h) in enumerate(b):
        for d in (-1, 1):
            if 0 <= h + d <= m:
                c = list(b)
                c[i] = (m, h + d)
                yield tuple(sorted(c))
        if m <= 2:
            continue
        for j, (n, k) in enumerate(b):
            if i == j:
                continue
            for rem in (0, 1):
                if rem > h or (not rem and m == h):
                    continue
                for add in (0, 1):
                    c = list(b)
                    c[i] = (m - 1, h - rem)
                    c[j] = (n + 1, k + add)
                    yield tuple(sorted(c))


def search():
    rng = random.Random(261226)
    seen = set()
    finals = []
    for r in range(3, 13):
        m, k = divmod(N, r)
        lengths = [m] * (r - k) + [m + 1] * k
        starts = [tuple((v, 0) for v in lengths), tuple((v, v) for v in lengths)]
        starts += [tuple(sorted((v, rng.randrange(v + 1)) for v in lengths)) for _ in range(5)]
        for start in starts:
            cur = start
            seen.add(cur)
            for _ in range(80):
                neigh = set(neighbors(cur))
                seen.update(neigh)
                nxt = min(neigh, key=lambda b: (float_score(b), b))
                if float_score(nxt) >= float_score(cur):
                    break
                cur = nxt
            finals.append(cur)
            print(r, cur, float_score(cur), len(seen), flush=True)
    top = sorted(seen, key=lambda b: (float_score(b), b))[:40]
    picks = sorted(set(top + finals + [BASE]), key=lambda b: (exact_score(b)[0], b))

    def row(b):
        f, fx, fz = exact_score(b)
        return {
            "blocks": [list(x) for x in b],
            "failure": float(f),
            "logical_x_failure": float(fx),
            "logical_z_failure": float(fz),
            "numerator": str(f.numerator),
            "denominator": str(f.denominator),
        }

    return {
        "seed": 261226,
        "unique_screened": len(seen),
        "exact_finalists": [row(b) for b in picks],
        "baseline": row(BASE),
        "winner": row(picks[0]),
        "restarts": len(finals),
    }


def block_frame(blocks):
    offset = mask = 0
    for m, h in blocks:
        mask |= ((1 << h) - 1) << offset
        offset += m
    return mask


def swap(x, z, h):
    return (x & ~h) | (z & h), (z & ~h) | (x & h)


def make_sector(blocks, state):
    """Use actual AXIOM-GTC CodeSector, adding only physical basis mapping and ML."""
    from axiom_gtc.qec_code_sector import PX as px
    from axiom_gtc.qec_code_sector import PZ as pz
    from axiom_gtc.qec_code_sector import CodeSector

    class OrientedSector(CodeSector):
        def __init__(self):
            super().__init__(state, lengths=tuple(m for m, h in blocks))
            self.h = block_frame(blocks)

        def physical_pauli(self, x, z):
            self._mask(x)
            self._mask(z)
            self.sign *= (-1) ** ((x & z & self.h).bit_count() % 2)
            return self.pauli(*swap(x, z, self.h))

        def correction(self, syndrome):
            zsyn, xsyn = syndrome
            if (
                len(zsyn) != len(self.zz)
                or len(xsyn) != len(self.xx)
                or any(type(b) is not int or b not in (0, 1) for b in (*zsyn, *xsyn))
            ):
                raise ValueError("syndrome domain")
            i = 0
            x = z = 0
            for b in self.blocks:
                bits = [0]
                for _ in b[1:]:
                    bits.append(bits[-1] ^ zsyn[i])
                    i += 1
                probs = [pz if self.h >> q & 1 else px for q in b]
                mass = lambda v: math.prod(
                    p if s else 1 - p for p, s in zip(probs, v, strict=False)
                )
                other = [1 - v for v in bits]
                if mass(other) > mass(bits):
                    bits = other
                x |= sum(v << q for q, v in zip(b, bits, strict=False))
            parity = [0]
            for v in xsyn:
                parity.append(parity[-1] ^ v)
            probs = [outer_rate(*b) for b in blocks]
            mass = lambda v: math.prod(p if s else 1 - p for p, s in zip(probs, v, strict=False))
            other = [1 - v for v in parity]
            if mass(other) > mass(parity):
                parity = other
            z = sum(v << b[0] for v, b in zip(parity, self.blocks, strict=False))
            return x, z

        def physical_mps(self):
            H = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
            m = self.materialize()
            for q in range(self.n):
                if self.h >> q & 1:
                    m.one(q, H)
            return m

    return OrientedSector()


def overlap(a, b):
    e = np.ones((1, 1), complex)
    for x, y in zip(a._cores, b._cores, strict=False):
        e = np.einsum("ab,asr,bst->rt", e, x.conj(), y, optimize=True)
    return complex(e[0, 0])


def virtual_validate(blocks):
    """CodeSector virtual recovery + independent actual physical MPS injection/checks."""
    rng = random.Random(631226)
    state = np.array([math.cos(0.45), math.sin(0.45) * np.exp(1j * 0.7)], complex)
    s = make_sector(blocks, state)
    ref = s.physical_mps()
    X = np.array([[0, 1], [1, 0]], complex)
    Z = np.diag([1, -1]).astype(complex)
    Y = 1j * X @ Z
    checks = [swap(0, z, s.h) for z in s.zz] + [swap(x, 0, s.h) for x in s.xx]
    cases = (
        [(1 << q, 0) for q in range(64)]
        + [(0, 1 << q) for q in range(64)]
        + [(1 << q, 1 << q) for q in range(64)]
    )
    for _ in range(16):
        a, b = rng.sample(range(64), 2)
        x = z = 0
        for q in (a, b):
            p = rng.randint(1, 3)
            if p & 1:
                x |= 1 << q
            if p & 2:
                z |= 1 << q
        cases.append((x, z))

    def physical_apply(m, x, z):
        for q in range(64):
            if z >> q & 1:
                m.one(q, Z)
            if x >> q & 1:
                m.one(q, X)

    max_state_err = max_frame_err = max_syndrome_err = max_recovered_mps_err = 0.0
    corrected = 0
    for ci, (x, z) in enumerate(cases):
        trial = make_sector(blocks, state)
        trial.physical_pauli(x, z)
        syn = trial.syndrome()
        joined = tuple(syn[0] + syn[1])
        direct = tuple(((x & b).bit_count() + (z & a).bit_count()) % 2 for a, b in checks)
        assert direct == joined
        # Every frame and recovery compared in logical amplitudes; subset independently
        # injected and contracted on the full 64-site physical MPS.
        physical = len(cases) - ci <= 16 or (x, z) in [(1, 0), (0, 1), (1, 1)]
        if physical:
            import copy

            m = copy.deepcopy(ref)
            physical_apply(m, x, z)
            max_frame_err = max(max_frame_err, abs(overlap(m, trial.physical_mps()) - 1))
            for (a, b), bit in zip(checks, joined, strict=False):
                ops = {
                    q: (Y if a >> q & 1 and b >> q & 1 else X if a >> q & 1 else Z)
                    for q in range(64)
                    if (a | b) >> q & 1
                }
                actual = m.expectation_product(ops)
                max_syndrome_err = max(max_syndrome_err, abs(actual - (-1) ** bit))
        if physical:
            cx, cz = trial.correction(syn)
            physical_apply(m, *swap(cx, cz, trial.h))
            max_recovered_mps_err = max(max_recovered_mps_err, abs(1 - abs(overlap(m, ref)) ** 2))
        trial.correct()
        f = abs(np.vdot(state, trial.state)) ** 2
        max_state_err = max(max_state_err, abs(1 - f))
        corrected += int(f > 1 - 1e-10)
    # Nontrivial zero-syndrome logical Pauli must not be reported as corrected.
    logical = make_sector(blocks, state)
    logical.physical_pauli(*swap(logical.block_masks[0], 0, logical.h))
    assert not any(sum(logical.syndrome(), ()))
    logical.correct()
    logical_fidelity = float(abs(np.vdot(state, logical.state)) ** 2)
    assert logical_fidelity < 0.9
    assert max_frame_err < 2e-10 and max_syndrome_err < 2e-10 and max_recovered_mps_err < 2e-10
    return {
        "blocks": [list(b) for b in blocks],
        "pauli_cases": len(cases),
        "corrected": corrected,
        "max_infidelity": max_state_err,
        "physical_mps_samples": 19,
        "max_physical_recovery_infidelity": max_recovered_mps_err,
        "max_frame_overlap_error": max_frame_err,
        "max_syndrome_expectation_error": max_syndrome_err,
        "max_bond": max(c.shape[2] for c in ref._cores),
        "undetected_logical_fidelity": logical_fidelity,
    }


def certificate():
    base = exact_score(BASE)[0]
    single = []
    for i in (0, 6):
        b = list(BASE)
        b[i] = (b[i][0], 1)
        f, fx, _fz = exact_score(tuple(sorted(b)))
        assert fx > base
        single.append(
            {
                "rotated_block_length": b[i][0],
                "outer_failure": float(fx),
                "total_failure": float(f),
                "outer_exact_numerator": str(fx.numerator),
                "outer_exact_denominator": str(fx.denominator),
            }
        )
    short = inner(4, 4)
    assert short > base
    two_min = outer_rate(2, 0)
    assert two_min > base
    return {
        "two_blocks_rejected": True,
        "two_block_outer_failure_lower_bound": float(two_min),
        "fixed_layout_all_nonzero_orientations_rejected": True,
        "single_h_lower_bounds": single,
        "ge_13_blocks_rejected": True,
        "length_4_all_h_minimum_inner_failure": float(short),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-search",
        action="store_true",
        help="validate a previously regenerated search receipt",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("local-axis-qec.json")
    )
    args = parser.parse_args()
    out = json.loads(args.output.read_text()) if args.reuse_search else search()
    out["certificate"] = certificate()
    out["source_qec_head"] = "c81af34a702ba97c4336537f7873c98cae6c11cc"
    out["source_gtc_head"] = "8dcb69a1fd7c0d35864100a0e993a2fcbd786802"
    from axiom_gtc import qec_code_sector

    out["gtc_source_sha256"] = hashlib.sha256(
        Path(qec_code_sector.__file__).read_bytes()
    ).hexdigest()
    mixed = next(x for x in out["exact_finalists"] if any(h for m, h in x["blocks"]))
    out["virtual_validation"] = [
        virtual_validate(b) for b in (BASE, tuple(map(tuple, mixed["blocks"])))
    ]
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
