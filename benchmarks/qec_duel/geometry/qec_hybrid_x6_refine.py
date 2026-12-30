"""Reissue finalist bounds using its exact deterministic minimum-weight X decoder through weight six."""

import argparse
import os
import subprocess

from qec64_k16_refine import PAR as PAR
from qec64_k16_refine import PX as PX
from qec64_k16_refine import SELECTOR as SELECTOR
from qec64_k16_refine import D as D
from qec64_k16_refine import Fraction as Fraction
from qec64_k16_refine import Path as Path
from qec64_k16_refine import add_x_check as add_x_check
from qec64_k16_refine import extension as extension
from qec64_k16_refine import json as json
from qec64_k16_refine import make_family as make_family
from qec64_k16_refine import math as math
from qec64_k16_refine import sha as sha
from qec64_k16_refine import zbound as zbound

GTC = "164393113f130fb025f8f2312e7a29b3500d630f"


def run(work):
    first = json.loads((D / "qec-hybrid-discovery.json").read_text())
    joint = json.loads((D / "qec-hybrid-joint.json").read_text())
    chosen = [
        joint["selected"],
        min(
            (
                v
                for v in joint["certified"]
                if any(k.startswith("hybrid") for k in v["proposed_by"])
            ),
            key=lambda v: Fraction(v["exact_upper"]),
        ),
    ]
    base = add_x_check(make_family(PAR), SELECTOR)
    work.mkdir(exist_ok=True, parents=True)
    words = work / "xwords16.txt"
    xe = work / "x6exact"
    if not words.exists():
        p = work / "x16"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-std=c++17",
                str(D / "qec_hybrid_x16_words.cpp"),
                "-o",
                str(p),
            ],
            check=True,
        )
        with words.open("w") as f:
            subprocess.run(
                [str(p)],
                input=" ".join(map(str, base[0] + base[2])) + "\n",
                text=True,
                stdout=f,
                check=True,
            )
    ww = list(map(int, words.read_text().split()))
    assert ww[0] == len(ww) - 1 == 2988846
    from collections import Counter

    assert Counter(w.bit_count() for w in ww[1:]) == {12: 24570, 14: 277200, 16: 2687076}
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-std=c++17",
            str(D / "qec_hybrid_x6_exact.cpp"),
            "-o",
            str(xe),
        ],
        check=True,
    )
    out = {}
    for v in chosen:
        T = int(v["mask"])
        assert T.bit_count() == 6
        code = extension(base, T)
        _sx, sz, _lx, lz = code
        sy = [sum(((a >> q) & 1) << i for i, a in enumerate(sz)) for q in range(64)]
        lg = [sum(((a >> q) & 1) << i for i, a in enumerate(lz)) for q in range(64)]
        inp = (
            f"{len(ww) - 1} {T}\n"
            + " ".join(map(str, ww[1:]))
            + "\n"
            + " ".join(map(str, sy))
            + "\n"
            + " ".join(map(str, lg))
            + "\n"
        )
        raw = subprocess.check_output(
            [str(xe)], input=inp, text=True, env={**os.environ, "OMP_NUM_THREADS": "8"}
        ).splitlines()
        head = raw[0].split()
        counts = {l.split()[0]: list(map(int, l.split()[1:])) for l in raw[1:]}
        assert counts["logical"] == v["X_logical_weights_0_through_14"][:13]
        exact = counts["fail"][1:]
        old = v["X_fail_upper_counts"]
        assert all(a <= b for a, b in zip(exact, old, strict=False))
        xu = (
            1
            - sum(math.comb(64, w) * PX**w * (1 - PX) ** (64 - w) for w in range(8))
            + sum(a * PX**w * (1 - PX) ** (64 - w) for w, a in enumerate([*exact, old[6]], 1))
        )
        _zl, zu = zbound(v["Z_units"], 64)
        hi = zu + xu - zu * xu
        out[str(T)] = {
            "mask": str(T),
            "sites": v["sites"],
            "proposed_by": v["proposed_by"],
            "source_exact_lower": v["exact_lower"],
            "source_exact_upper": v["exact_upper"],
            "exact_X_minweight_failure_counts_0_6": counts["fail"],
            "ambiguous_groups": int(head[1]),
            "unique_ambiguous_errors": int(head[3]),
            "X_logical_counts_0_12": counts["logical"],
            "X_old_counts_1_7": old,
            "X_new_counts_through7": [*exact, old[6]],
            "exact_X_upper": str(xu),
            "exact_upper": str(hi),
            "failure_upper": float(hi),
            "failure_lower": v["failure_lower"],
            "upper_reduction_fraction": float(1 - hi / Fraction(v["exact_upper"])),
            "strict_win_T12": hi < Fraction(first["frozen_T12_exact_lower"]),
            "strict_win_T4": hi < Fraction(first["T4_exact_lower"]),
        }
        print(T, out[str(T)]["failure_upper"], counts["fail"], flush=True)
    return {
        "scope": "Complete selected-candidate physical nontrivial logical differences through weight12, all ambiguous errors through weight6. Exact failure counts for deterministic minimum-weight smallest-mask representative; not full ML decoder. Weight7 retained conservative union and higher weights omitted tail; same independent X/Z ideal model. Prior ML lower preserved.",
        "source_GTC_head": GTC,
        "source_APEDP_head": "51a149daa9cf8b88ccb086d6f3f0439462f8347a",
        "active_word_counts": {"12": 24570, "14": 277200, "16": 2687076},
        "active_words_sha256": sha(words),
        "candidates": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(run(a.work), indent=2) + "\n")
