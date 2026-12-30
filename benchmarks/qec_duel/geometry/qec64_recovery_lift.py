"""Lift decoded stabilizer cosets to physical Pauli recovery, audit gate faults.

Exact bounded recovery protocol: frozen <=1 extraction MAP observed-history
decoder, deterministic Pauli representative, independent stochastic faults after
each actual one-qubit correction gate. Enumerate 0/1 extraction AND 0/1 recovery
events, bound omitted probability. No real device timing/routing or threshold.
"""

import itertools
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from qec64_noise_stress import source_arms
from qec64_noisy_extraction import class_table, commutation, signatures

D = Path(__file__).parent


class PauliLift:
    """Independent GF(2) right inverse; prefer weight 0/1/2 exact lookup."""

    def __init__(self, code):
        self.code = code
        self.sx, self.sz, self.lx, self.lz = code
        self.columns = [
            [(commutation(1 << q, 0, *code), 1 << q, 0), (commutation(0, 1 << q, *code), 0, 1 << q)]
            for q in range(64)
        ]
        self.single = []
        self.lookup = {0: (0, 0)}
        self.elim = {}
        for _q, pair in enumerate(self.columns):
            a, x, _ = pair[0]
            b, _, z = pair[1]
            self.single.append([(a, x, 0), (b, 0, z), (a ^ b, x, z)])
            for label, x, z in pair:
                while label:
                    h = label.bit_length() - 1
                    if h in self.elim:
                        c, u, v = self.elim[h]
                        label ^= c
                        x ^= u
                        z ^= v
                    else:
                        self.elim[h] = (label, x, z)
                        break
        assert len(self.elim) == 65
        for row in self.single:
            for label, x, z in row:
                self.lookup.setdefault(label, (x, z))
        for i, j in itertools.combinations(range(64), 2):
            for a, x, z in self.single[i]:
                for b, u, v in self.single[j]:
                    self.lookup.setdefault(a ^ b, (x ^ u, z ^ v))
        self.stabilizers = [(v, 0) for v in self.sx] + [(0, v) for v in self.sz]
        self.cache = {}

    def lift(self, target):
        if type(target) is not int or not 0 <= target < 1 << 65:
            raise ValueError("target")
        if target in self.cache:
            return self.cache[target]
        if target in self.lookup:
            x, z = self.lookup[target]
        else:
            t = target
            x = z = 0
            while t:
                c, u, v = self.elim[t.bit_length() - 1]
                t ^= c
                x ^= u
                z ^= v
            # Strictly decreasing deterministic local stabilizer reduction.
            while True:
                w = (x | z).bit_count()
                best = (w, x, z)
                for u, v in self.stabilizers:
                    a, b = x ^ u, z ^ v
                    c = (a | b).bit_count()
                    if c < best[0]:
                        best = (c, a, b)
                if best[0] == w:
                    break
                _, x, z = best
        assert commutation(x, z, *self.code) == target
        self.cache[target] = (x, z)
        return x, z


def protocol_hist(ticks, code):
    sig = signatures(ticks, *code, 3)
    fail, counts = class_table(sig, 3, False)
    lift = PauliLift(code)
    hist = defaultdict(lambda: [0, 0, 0])
    selected = Counter()
    for obs, cs in counts.items():
        winner = 0 if obs == 0 else min(cs, key=lambda t: (-cs[t], t))
        x, z = lift.lift(winner)
        sites = [q for q in range(64) if (x | z) >> q & 1]
        w = len(sites)
        total = sum(cs.values())
        f0 = total - cs[winner]
        # All intended Pauli corrections commute up to global phase with their
        # own output Pauli faults; a fault's residual coset label XORs into the target.
        good1 = 0
        for q in sites:
            for label, _, _ in lift.single[q]:
                good1 += cs[winner ^ label]
        f1 = 3 * w * total - good1
        hist[w][0] += total
        hist[w][1] += f0
        hist[w][2] += f1
        selected[w] += 1
    assert sum(v[0] for v in hist.values()) == 15 * len(sig)
    assert sum(v[1] for v in hist.values()) == fail
    return hist, selected, len(sig), len(lift.lookup)


def risk(hist, L, p, pr):
    p0 = (1 - p) ** L
    p1 = p * (1 - p) ** (L - 1) / 15
    lower = Fraction(0)
    covered = p0
    for w, (total, f0, f1) in hist.items():
        r0 = (1 - pr) ** w
        r1 = pr * (1 - pr) ** (w - 1) / 3 if w else Fraction(0)
        lower += p1 * (f0 * r0 + f1 * r1)
        covered += p1 * total * (r0 + 3 * w * r1)
    tail = 1 - covered
    assert tail >= 0
    return {
        "extraction_p": float(p),
        "recovery_gate_p": float(pr),
        "failure_lower": float(lower),
        "failure_upper": float(lower + tail),
        "omitted_mass": float(tail),
    }


def run():
    out = {}
    for name, code, ticks in source_arms():
        hist, chosen, L, lookup = protocol_hist(ticks, code)
        out[name] = {
            "locations": L,
            "lookup_size_weight_le2": lookup,
            "correction_gate_count_by_observation": dict(chosen),
            "histogram_units_total_fail0_fail1": dict(hist),
            "max_recovery_gates": max(hist),
            "mean_recovery_gates_given_single_extraction_event": sum(
                w * t[0] for w, t in hist.items()
            )
            / (15 * L),
            "bounds": [
                risk(hist, L, p, pr)
                for p in (Fraction(1, 10_000_000), Fraction(1, 100_000))
                for pr in (p, 5 * p)
            ],
        }
        print(
            name,
            "locations",
            L,
            "max correction",
            max(hist),
            "mean",
            out[name]["mean_recovery_gates_given_single_extraction_event"],
            flush=True,
        )
    return {
        "source_APEDP_head": "f80aa3149783b24f35122d35ecf992c0626b7b75",
        "scope": "Observed noisy histories; fixed <=1 extraction MAP decoder, deterministic actual physical Pauli correction masks from full rank syndrome/logical map. One physical correction gate per nonzero data site; independent uniform XYZ recovery-gate noise. Exact <=1 extraction and <=1 recovery protocol and rigorous omitted mass; not optimal multi-fault decoder, not hardware.",
        "arms": out,
    }


if __name__ == "__main__":
    r = run()
    (D / "qec64-recovery-lift.json").write_text(json.dumps(r, indent=2) + "\n")
