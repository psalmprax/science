"""Exact indexed heterogeneous 0/1/2 underlying-event MAP and held-out sampling.

Weights use exact event odds p_i/(1-p_i), not equal-rate or uniform-location
approximations. Adjacent-idle pair shocks are separate independent synthetic
event locations as in the admitted model, not hardware-calibrated crosstalk.
"""

import hashlib
import itertools
import json as json
import math
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path as Path

from qec64_multifault import ARMS, replay_circuit, wilson
from qec64_noise_stress import MODELS, P, events
from qec64_noisy_extraction import forward

SOURCE = "4f7598bc1e84c99bb39b6b0a6ef7c35f83f83967"
SEED = 261230
SAMPLES = 1000
MODES = ("observed_only", "perfect_terminal")
READOUT_MODES = ("noisy_logical_Z_readout", "noisy_logical_X_readout")


class WeightedIndex:
    def __init__(self, ev, rate, multipliers):
        if len(ev) < 2:
            raise ValueError("at least two event locations required")
        self.ev = ev
        self.count = Counter(k for k, _ in ev)
        self.p = {k: Fraction(rate) * multipliers[k] for k in self.count}
        if any(not 0 <= p < 1 for p in self.p.values()):
            raise ValueError("invalid event probability")
        self.odds = {k: p / (1 - p) for k, p in self.p.items()}
        weights = {(k, len(v)): self.odds[k] / len(v) for k, v in ev}
        if any(not v for _, v in ev):
            raise ValueError("empty event alphabet")
        self.den = math.lcm(*(w.denominator for w in weights.values()))
        self.units = {k: int(w * self.den) for k, w in weights.items()}
        self.single = defaultdict(Counter)
        self.same = defaultdict(Counter)
        self.event_units = []
        for k, vals in ev:
            u = self.units[k, len(vals)]
            self.event_units.append(u * len(vals))
            local = Counter(vals)
            for (s, t), n in local.items():
                self.single[s][t] += u * n
            for (a, x), n in local.items():
                for (b, y), m in local.items():
                    self.same[a ^ b][x ^ y] += u * u * n * m
        self.keys = tuple(self.single)
        self.total = sum(self.event_units)
        self.squares = sum(u * u for u in self.event_units)
        self.pair_units = (self.total * self.total - self.squares) // 2
        if self.pair_units <= 0:
            raise ValueError("no supported two-event pair")
        assert sum(sum(c.values()) for c in self.single.values()) == self.total
        assert sum(sum(c.values()) for c in self.same.values()) == self.squares
        self.cumulative = list(itertools.accumulate(self.event_units))
        self.zero = math.prod((1 - self.p[k]) ** n for k, n in self.count.items())
        self.one = self.zero * Fraction(self.total, self.den)
        self.two = self.zero * Fraction(self.pair_units, self.den * self.den)
        self.tail = 1 - self.zero - self.one - self.two
        assert self.tail >= 0

    def double(self, s):
        """Unordered distinct event-location pair mass in units den²."""
        out = Counter()
        groups = self.single
        for a in self.keys:
            b = s ^ a
            if a > b:
                continue
            second = groups.get(b)
            if second is None:
                continue
            scale = 1 if a == b else 2
            for x, c in groups[a].items():
                for y, d in second.items():
                    out[x ^ y] += scale * c * d
        out.subtract(self.same.get(s, {}))
        assert all(v >= 0 and v % 2 == 0 for v in out.values())
        return {k: v // 2 for k, v in out.items() if v}

    def masses(self, s, double=None):
        out = Counter(self.double(s) if double is None else double)
        for t, v in self.single.get(s, {}).items():
            out[t] += v * self.den
        if s == 0:
            out[0] += self.den * self.den
        return out

    def old_masses(self, s):
        out = Counter(self.single.get(s, {}))
        if s == 0:
            out[0] += self.den
        return out

    @staticmethod
    def choice(c):
        return min(c, key=lambda t: (-c[t], t)) if c else 0

    def sample(self, rng):
        """Draw exact odds-product weighted pair, conditioned on distinct locations."""
        i = bisect_right(self.cumulative, rng.randrange(self.total))
        j = i
        rejected = 0
        # Reject the entire ordered pair on equality; retaining i would bias it.
        while j == i:
            if rejected:
                i = bisect_right(self.cumulative, rng.randrange(self.total))
            j = bisect_right(self.cumulative, rng.randrange(self.total))
            if i == j:
                rejected += 1
        a, x = rng.choice(self.ev[i][1])
        b, y = rng.choice(self.ev[j][1])
        return (a ^ b, x ^ y), i, j, rejected

    def exact_pair_categories(self):
        groups = defaultdict(list)
        for (k, _), u in zip(self.ev, self.event_units, strict=False):
            groups[k].append(u)
        sums = {k: sum(v) for k, v in groups.items()}
        sq = {k: sum(u * u for u in v) for k, v in groups.items()}
        out = {}
        for a, b in itertools.combinations_with_replacement(sorted(groups), 2):
            q = sums[a] * sums[b] if a != b else (sums[a] ** 2 - sq[a]) // 2
            out[a + "+" + b] = float(Fraction(q, self.pair_units))
        return out


def evaluate(ev, p, model, n, seed, code=None):
    d = WeightedIndex(ev, p, model)
    rng = random.Random(seed)
    heldout = defaultdict(Counter)
    categories = Counter()
    rejected = 0
    for _ in range(n):
        (s, t), i, j, r = d.sample(rng)
        assert i != j
        heldout[s][t] += 1
        categories["+".join(sorted((ev[i][0], ev[j][0])))] += 1
        rejected += r
    old_fail = new_fail = fixed = regressed = unknown = unsupported = 0
    if code is not None:
        from qec64_recovery_lift import PauliLift

        lift = PauliLift(code)
        joint = defaultdict(lambda: [0, 0, 0])
    for s, truth in heldout.items():
        old_mass = d.old_masses(s)
        old = d.choice(old_mass)
        double = d.double(s)
        new_mass = d.masses(s, double)
        new = d.choice(new_mass)
        if not old_mass:
            unknown += sum(truth.values())
        # Every sampled pair has nonzero exact pair support, including shock overlaps.
        assert all(double.get(t, 0) > 0 for t in truth)
        old_fail += sum(v for t, v in truth.items() if t != old)
        new_fail += sum(v for t, v in truth.items() if t != new)
        fixed += sum(v for t, v in truth.items() if t == new and t != old)
        regressed += sum(v for t, v in truth.items() if t != new and t == old)
        if code is not None:
            x, z = lift.lift(new)
            sites = [q for q in range(64) if (x | z) >> q & 1]
            w = len(sites)
            total = sum(truth.values())
            good1 = sum(truth[new ^ label] for q in sites for label, _, _ in lift.single[q])
            joint[w][0] += total
            joint[w][1] += total - truth[new]
            joint[w][2] += 3 * w * total - good1
    # Exact zero/one contribution of both choices, not estimates. Cauchy bound
    # applies in weighted integer units; includes zero-event mass at s=0.
    old_units = new_units = changed = skips = 0
    count0 = sum(d.single.get(0, {}).values())
    sq = sum(sum(c.values()) ** 2 for s, c in d.single.items() if s)
    for s in set(d.single) | {0}:
        c = d.old_masses(s)
        old = d.choice(c)
        total = sum(c.values())
        old_units += total - c[old]
        if s == 0:
            # At zero syndrome, 0-fault choice dominates all <=2 other histories
            # if its weight alone exceeds combined single/pair likelihood.
            safe = 2 * d.den * d.den > 2 * d.total * d.den + 2 * d.pair_units
        else:
            gap = c[old] - max([0] + [v for k, v in c.items() if k != old])
            safe = 2 * d.den * gap > 2 * count0 * total + sq
        if safe:
            new = old
            skips += 1
        else:
            new = d.choice(d.masses(s))
        changed += new != old
        new_units += total - c[new]
    old_risk = d.zero * Fraction(old_units, d.den)
    new_risk = d.zero * Fraction(new_units, d.den)
    report = {
        "event_locations": len(ev),
        "location_types": dict(d.count),
        "integer_denominator": str(d.den),
        "single_observations": len(d.single),
        "single_target_cells": sum(len(v) for v in d.single.values()),
        "same_location_correction_cells": sum(len(v) for v in d.same.values()),
        "heldout_samples": n,
        "heldout_distinct_observations": len(heldout),
        "sample_pair_type_counts": dict(categories),
        "exact_conditional_pair_type_probabilities": d.exact_pair_categories(),
        "rejected_equal_location_draws": rejected,
        "old_failures": old_fail,
        "new_failures": new_fail,
        "fixed_by_new": fixed,
        "regressed_by_new": regressed,
        "old_unknown_histories": unknown,
        "new_unknown_histories": unsupported,
        "old_conditional_failure": old_fail / n,
        "new_conditional_failure": new_fail / n,
        "old_wilson_95": wilson(old_fail, n),
        "new_wilson_95": wilson(new_fail, n),
        "old_le1_failure_units": str(old_units),
        "new_le1_failure_units": str(new_units),
        "exact_le1_failure_old": float(old_risk),
        "exact_le1_failure_new": float(new_risk),
        "single_history_decisions_changed": changed,
        "single_histories_proven_unchanged": skips,
        "exact_probability_two_events": float(d.two),
        "exact_probability_ge3_events": float(d.tail),
        "rigorous_full_map_risk_interval_from_le1": [
            float(old_risk),
            float(new_risk + d.two + d.tail),
        ],
        "estimated_le2_risk_old": float(old_risk) + float(d.two) * old_fail / n,
        "estimated_le2_risk_new": float(new_risk) + float(d.two) * new_fail / n,
        "estimated_le2_new_wilson_95": [
            float(new_risk) + float(d.two) * v for v in wilson(new_fail, n)
        ],
    }
    if code is not None:
        assert (
            sum(v[0] for v in joint.values()) == n and sum(v[1] for v in joint.values()) == new_fail
        )
        report["physical_recovery_on_sampled_two_events"] = {
            "histogram_gates_total_fail0_fail1": dict(joint),
            "mean_correction_gates": sum(w * t[0] for w, t in joint.items()) / n,
            "max_correction_gates": max(joint),
            "rates": [],
        }
        for pr in (p, 5 * p):
            low = Fraction(0)
            covered = Fraction(0)
            for w, (total, f0, f1) in joint.items():
                r0 = (1 - pr) ** w
                r1 = pr * (1 - pr) ** (w - 1) / 3 if w else Fraction(0)
                low += f0 * r0 + f1 * r1
                covered += total * (r0 + 3 * w * r1)
            report["physical_recovery_on_sampled_two_events"]["rates"].append(
                {
                    "recovery_gate_p": float(pr),
                    "sample_empirical_risk_le1_recovery": float(low / n),
                    "sample_empirical_upper_with_ge2_recovery_tail": float((low + n - covered) / n),
                    "sample_exact_mean_omitted_ge2_recovery": float(1 - covered / n),
                }
            )
    return report


def run(modes, n, source, stress, arms=ARMS, joint=False):
    r = json.loads(source.read_text())
    prior = json.loads(stress.read_text())
    result = {}
    for name in arms:
        code, ticks, sigs = replay_circuit(r, name)
        result[name] = {}
        # Confirm actual synthetic neighboring-idle pair XOR on independent forward simulator.
        ids = {
            (ti, ticks[ti][oi][1]): (ti, oi, vs)
            for ti, oi, vs in sigs
            if ticks[ti][oi][0] == "idle" and ticks[ti][oi][1] < 64
        }
        checks = 0
        for (ti, q), a in ids.items():
            b = ids.get((ti, q + 1)) if q < 63 else None
            if b:
                for i in (0, 1):
                    assert (
                        forward(ticks, *code, 3, {a[:2]: i + 1, b[:2]: i + 1}) == a[2][i] ^ b[2][i]
                    )
                    checks += 1
                if checks >= 64:
                    break
        result[name]["independent_shock_checks"] = checks
        for mode in modes:
            result[name][mode] = {}
            for label, model in MODELS.items():
                ev = events(ticks, sigs, code, 3, mode, bool(model["shock"]))
                rows = []
                for p, old in zip(P, prior["arms"][name][mode][label], strict=False):
                    x = evaluate(ev, p, model, n, SEED, code if joint else None)
                    assert math.isclose(
                        x["exact_le1_failure_old"],
                        old["failure_lower"],
                        rel_tol=1e-14,
                        abs_tol=1e-25,
                    )
                    rows.append({"p": float(p), **x})
                    print(
                        name,
                        mode,
                        label,
                        float(p),
                        x["old_failures"],
                        x["new_failures"],
                        flush=True,
                    )
                result[name][mode][label] = rows
        yield name, result[name]


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).with_name("qec64-noisy-extraction-final.json")
    )
    parser.add_argument(
        "--stress", type=Path, default=Path(__file__).with_name("qec64-noise-stress.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("qec64-weighted-multifault.json")
    )
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--arm", choices=ARMS, help="run only one arm for independent sharding")
    parser.add_argument(
        "--joint",
        action="store_true",
        help="observed-only and physical correction gate audit on held-out pairs",
    )
    parser.add_argument(
        "--readout", action="store_true", help="run destructive logical X/Z readout tasks instead"
    )
    args = parser.parse_args()
    modes = ("observed_only",) if args.joint else READOUT_MODES if args.readout else MODES
    out = {
        "source_head": SOURCE,
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "stress_sha256": hashlib.sha256(args.stress.read_bytes()).hexdigest(),
        "seed": SEED,
        "samples": args.samples,
        "modes": list(modes),
        "rounds": 3,
        "models": {k: {j: str(v) for j, v in m.items()} for k, m in MODELS.items()},
        "arms": {},
    }
    for name, data in run(
        modes, args.samples, args.source, args.stress, (args.arm,) if args.arm else ARMS, args.joint
    ):
        out["arms"][name] = data
        args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
