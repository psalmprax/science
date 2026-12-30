"""Circuit-derived low-weight physical recovery witnesses for the frozen noisy circuits.

A full residual physical Pauli mask is propagated backward through each real
Clifford circuit alongside the previously certified syndrome/logical signature.
Decoder cosets are unchanged; use the cheapest verified witness (or previous
lift) and stabilizer descent. Exact 0/1 extraction + 0/1 recovery mass is replayed.
"""

import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from qec64_noise_stress import source_arms
from qec64_noisy_extraction import N, Q, class_table, commutation, signatures
from qec64_recovery_lift import PauliLift, risk

D = Path(__file__).parent
M = (1 << 64) - 1


def mask_signatures(ticks):
    """Suffix images are full physical residual masks X low64, Z high64."""
    x = [0] * Q
    z = [0] * Q
    for q in range(N):
        x[q] = 1 << q
        z[q] = 1 << (64 + q)
    out = {}
    for ti, tick in reversed(list(enumerate(ticks))):
        for oi, op in reversed(list(enumerate(tick))):
            kind, q, *r = op
            if kind == "cx":
                t = r[0]
                vals = [
                    (x[q] if b & 1 else 0)
                    ^ (z[q] if b & 2 else 0)
                    ^ (x[t] if b & 4 else 0)
                    ^ (z[t] if b & 8 else 0)
                    for b in range(1, 16)
                ]
                x[q] ^= x[t]
                z[t] ^= z[q]
            elif kind == "idle":
                vals = [x[q], z[q], x[q] ^ z[q]]
            elif kind.startswith("read"):
                vals = [0]
                x[q] = z[q] = 0
            else:
                vals = [z[q] if kind == "prepx" else x[q]]
                x[q] = z[q] = 0
            out[ti, oi] = vals
    return out


class CircuitWitnessLift:
    def __init__(self, ticks, code, sigs, rounds=3):
        self.code = code
        self.base = PauliLift(code)
        self.lookup = {}
        self.cache = {}
        masks = mask_signatures(ticks)
        offset = 63 * rounds
        self.checked = 0
        for ti, oi, vals in sigs:
            w = masks[ti, oi]
            assert len(vals) == len(w)
            for s, m in zip(vals, w, strict=False):
                x, z = m & M, m >> 64
                target = s >> offset
                assert commutation(x, z, *code) == target
                self.checked += 1
                # Choose minimum weight then deterministic mask order.
                cand = ((x | z).bit_count(), x, z)
                old = self.lookup.get(target)
                if old is None or cand < old:
                    self.lookup[target] = cand

    def lift(self, target):
        if target in self.cache:
            return self.cache[target]
        x, z = self.base.lift(target)
        best = ((x | z).bit_count(), x, z)
        if target in self.lookup:
            best = min(best, self.lookup[target])
        # Include compatible XOR compositions of single-circuit witnesses.
        # This is bounded representative search, not all pair physical masks.
        for a, (w, u, v) in self.lookup.items():
            b = self.lookup.get(a ^ target)
            if b is None:
                continue
            u2, v2 = u ^ b[1], v ^ b[2]
            best = min(best, ((u2 | v2).bit_count(), u2, v2))
            if best[0] == 0:
                break
        _, x, z = best
        while True:
            w = (x | z).bit_count()
            best = (w, x, z)
            for u, v in self.base.stabilizers:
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


def protocol(ticks, code):
    sig = signatures(ticks, *code, 3)
    fail, counts = class_table(sig, 3, False)
    lift = CircuitWitnessLift(ticks, code, sig)
    # Weighted mask-only comparison to the exact previous implementation.
    hist = defaultdict(lambda: [0, 0, 0])
    old_total = new_total = 0
    old_max = new_max = 0
    improved = tied = 0
    for obs, cs in counts.items():
        winner = 0 if obs == 0 else min(cs, key=lambda t: (-cs[t], t))
        u, v = lift.base.lift(winner)
        old_w = (u | v).bit_count()
        x, z = lift.lift(winner)
        sites = [q for q in range(64) if (x | z) >> q & 1]
        w = len(sites)
        total = sum(cs.values())
        f0 = total - cs[winner]
        assert w <= old_w
        old_total += old_w * total
        new_total += w * total
        old_max = max(old_max, old_w)
        new_max = max(new_max, w)
        improved += int(w < old_w)
        tied += int(w == old_w)
        good1 = 0
        for q in sites:
            for label, _, _ in lift.base.single[q]:
                good1 += cs[winner ^ label]
        f1 = 3 * w * total - good1
        hist[w][0] += total
        hist[w][1] += f0
        hist[w][2] += f1
    assert (
        sum(v[0] for v in hist.values()) == 15 * len(sig)
        and sum(v[1] for v in hist.values()) == fail
    )
    return {
        "locations": len(sig),
        "full_physical_outcomes_verified": lift.checked,
        "distinct_circuit_witness_cosets": len(lift.lookup),
        "unique_target_queries": len(lift.cache),
        "observations_weight_improved": improved,
        "observations_tied": tied,
        "reference_mean_gates": old_total / (15 * len(sig)),
        "optimized_mean_gates": new_total / (15 * len(sig)),
        "reference_max_gates": old_max,
        "optimized_max_gates": new_max,
        "histogram_units_total_fail0_fail1": dict(hist),
        "bounds": [
            risk(hist, len(sig), p, pr)
            for p in (Fraction(1, 10_000_000), Fraction(1, 100_000))
            for pr in (p, 5 * p)
        ],
    }


def run():
    out = {}
    for name, code, ticks in source_arms():
        r = protocol(ticks, code)
        out[name] = r
        print(
            name,
            r["reference_mean_gates"],
            r["optimized_mean_gates"],
            r["reference_max_gates"],
            r["optimized_max_gates"],
            flush=True,
        )
    return {
        "source_APEDP_head": "4f7598bc1e84c99bb39b6b0a6ef7c35f83f83967",
        "arms": out,
        "scope": "Same frozen three-round observed-only <=1 MAP decoder and independent uniform extraction/recovery noise. Verify all single-event physical witness signatures, search one/two representative compositions and strict weight reduction; exact 0/1 extraction and 0/1 recovery protocol. No optimum representative, hardware routing, or multi-fault universal guarantee.",
    }


if __name__ == "__main__":
    r = run()
    (D / "qec64-witness-recovery.json").write_text(json.dumps(r, indent=2) + "\n")
