"""Selected T4 higher-rate candidate replay; not a new global search."""

from qec64_k16_study import PAR as PAR
from qec64_k16_study import PX as PX
from qec64_k16_study import D as D
from qec64_k16_study import Fraction as Fraction
from qec64_k16_study import Path as Path
from qec64_k16_study import add_x_check as add_x_check
from qec64_k16_study import argparse as argparse
from qec64_k16_study import as_json as as_json
from qec64_k16_study import extension as extension
from qec64_k16_study import hist as hist
from qec64_k16_study import json as json
from qec64_k16_study import macwilliams as macwilliams
from qec64_k16_study import make_family as make_family
from qec64_k16_study import math as math
from qec64_k16_study import oracle64 as oracle64
from qec64_k16_study import os as os
from qec64_k16_study import sha as sha
from qec64_k16_study import subprocess as subprocess
from qec64_k16_study import tempfile as tempfile
from qec64_k16_study import virtual as virtual
from qec64_k16_study import xbound as xbound
from qec64_k16_study import zbound as zbound

ATTACHMENT = 4296016136
SELECTOR = 107112
SOURCE = "bdc616ca71b0a621988790e3dc1ba23a6917c8b1"


def selected_code():
    return extension(add_x_check(make_family(PAR), SELECTOR), ATTACHMENT)


def run(virtual_check=False):
    old = json.loads((D / "qec64-k16-study.json").read_text())
    active = add_x_check(make_family(PAR), SELECTOR)
    code = selected_code()
    sx, _sz, _lx, _lz = code
    assert active[1] == list(map(int, old["initial"]["sz"]))
    active_stabs = hist(active[0], 63)
    assert min(i for i, v in enumerate(active_stabs) if i and v) == 16
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "weight"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-std=c++17",
                str(D / "qec64_k16_parity_weight.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        rows = active[1][:-1]
        inp = " ".join(map(str, [len(rows), 1, *rows, ATTACHMENT])) + "\n"
        B = list(
            map(
                int,
                subprocess.check_output(
                    [str(exe)],
                    input=inp,
                    text=True,
                    env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")},
                ).split(),
            )
        )
    A = macwilliams(B, 64)
    assert macwilliams(A, 64) == B
    S = hist(sx, 64)
    L = [a - b for a, b in zip(A, S, strict=False)]
    assert min(L) >= 0
    assert L[:15] == [0] * 9 + [13, 0, 970, 24570, 19898, 277200]
    u = oracle64(code)
    assert u == 227384
    f6 = old["initial"]["exact_weight6_ML_failure_patterns"]
    assert (
        sum(
            (int(k) - 1) * v
            for k, v in old["initial"]["ambiguity_syndrome_group_histogram"].items()
        )
        == f6
    )
    # Active syndrome is unchanged; min active stabilizer weight 16 means
    # all distinct active errors of wt <=6 are still distinct logical classes
    # within each syndrome. Replace only active-active wt6 pair union by
    # exact m-1 group loss. Any extra error if spectator witness wins is
    # covered by the cross-spectator pair union. No spectator-spectator
    # logical pair is possible at wt6 (active difference wt<=10).
    pair_overcount = 24570 * math.comb(12, 6) // 2 - f6
    xu, fc = xbound(L, 64)
    fc[5] -= pair_overcount
    xu -= pair_overcount * PX**6 * (1 - PX) ** 58
    xl = f6 * PX**6 * (1 - PX) ** 58
    zl, zu = zbound(u, 64)
    lo = zl + xl - zl * xl
    hi = zu + xu - zu * xu
    return {
        "source_APEDP_head": SOURCE,
        "parent_receipt_sha256": sha(D / "qec64-k16-study.json"),
        "physical_allocated": 64,
        "logical_qubits": 16,
        "selector": SELECTOR,
        "attachment_mask": str(ATTACHMENT),
        "attachment_sites": [q for q in range(63) if ATTACHMENT >> q & 1],
        **as_json(code),
        "active_X_stabilizer_weight_histogram": active_stabs,
        "active_only_X6_failure_lower_patterns": f6,
        "active_X6_pair_union_overcount": pair_overcount,
        "X_dual_weight_histogram": B,
        "X_classical_weight_histogram": A,
        "X_stabilizer_weight_histogram": S,
        "X_logical_weights_0_through_14": L[:15],
        "X_distance": 9,
        "Z_distance_lower": 7,
        "z_units": u,
        "X_failure_count_upper_weights_1_through_7": fc,
        "X_failure_lower": float(xl),
        "X_failure_upper": float(xu),
        "failure_lower": float(lo),
        "failure_upper": float(hi),
        "exact_lower": str(lo),
        "exact_upper": str(hi),
        "frozen_T12_exact_lower": old["frozen_T12_exact_lower"],
        "frozen_T12_exact_upper": old["frozen_T12_exact_upper"],
        "T2_exact_lower": old["selected"]["exact_lower"],
        "T2_exact_upper": old["selected"]["exact_upper"],
        "strictly_better_than_T2": hi < Fraction(old["selected"]["exact_lower"]),
        "strictly_better_than_T12": hi < Fraction(old["frozen_T12_exact_lower"]),
        "virtual": virtual(code) if virtual_check else None,
        "scope": "selected candidate exact iid biased ideal code-capacity X7/Z4 bounds; previous broad search artifacts unavailable; no global optimum, circuit-noise or hardware claim; no default promotion",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--virtual", action="store_true")
    p.add_argument("--output", type=Path, default=D / "qec64-k16-refine.json")
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.virtual), indent=2) + "\n")
