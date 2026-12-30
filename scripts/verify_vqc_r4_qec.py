"""Existing 64/12 CSS ideal-syndrome recovery plus matched logical readout.

Does not simulate physical gate construction/noise or change the code, decoder,
fault threshold, or code-distance certificate. CPU query comparison only.
"""

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from apedp_dyn.vqc_batch_verifier import DenseBatchOracle
from apedp_dyn.vqc_exact_oracle import DenseExact, cyclo_to_exact


def run():
    import numpy as np
    from axiom_gtc import exact_batch_readout as batch_module
    from axiom_gtc import multi_css_sector as sector_module
    from axiom_gtc import parity_twelve_css64 as code_module
    from axiom_gtc.exact_batch_readout import BatchFrameSimulator
    from axiom_gtc.exact_frame_simulator import ExactFrameSimulator
    from axiom_gtc.multi_css_sector import MultiCSSDecoder, MultiCSSSector
    from axiom_gtc.parity_twelve_css64 import parity_twelve_css64

    code = parity_twelve_css64()
    assert code.n == 64 and code.k == 12
    decoder = MultiCSSDecoder(code, radius_x=2, radius_z=2)
    gates = (
        [["H", q] for q in range(12)]
        + [["T", q] for q in (0, 3, 7, 11)]
        + [["CX", q, q + 1] for q in range(11)]
        + [["H", q] for q in (1, 5, 9)]
    )
    d = DenseExact(12).run(gates)
    o = DenseBatchOracle(d)
    m = {
        "H": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        "T": np.diag([1, np.exp(1j * np.pi / 4)]),
        "CX": np.eye(4)[[0, 3, 2, 1]],
    }
    sec = MultiCSSSector(code)
    for op, *q in gates:
        sec.logical(m[op], q)
    target = np.array([v.complex() for v in d.v])
    np.testing.assert_allclose(sec.state, target, atol=2e-13, rtol=0)
    rng = random.Random(202701041)
    panels = []
    for j in range(24):
        x = sum(1 << q for q in rng.sample(range(64), j % 3))
        z = sum(1 << q for q in rng.sample(range(64), (j // 3) % 3))
        sec = MultiCSSSector(code, target).pauli(x, z)

        def sig(a, rows):
            return sum(((a & v).bit_count() % 2) << k for k, v in enumerate(rows))

        syn = (sig(x, code.sz), sig(z, code.sx))
        assert sec.syndrome() == syn
        rep = decoder.representative(syn)
        assert rep is not None
        a, b = x ^ rep[0], z ^ rep[1]
        assert not sig(a, code.sz) and not sig(b, code.sx)
        assert not sig(a, code.lz) and not sig(b, code.lx)
        assert sec.correct(decoder) == syn
        np.testing.assert_allclose(abs(sec.state) ** 2, abs(target) ** 2, atol=2e-13, rtol=0)
        panels.append(
            {
                "x": x,
                "z": z,
                "syndrome": list(syn),
                "recovery": list(rep),
                "residual_logical_x": 0,
                "residual_logical_z": 0,
            }
        )
    # Explicit undetectable logical control must alter chosen state's observable.
    witness = MultiCSSSector(code, target).pauli(0, code.lz[0])
    assert witness.syndrome() == (0, 0)
    assert witness.correct(decoder) == (0, 0)
    assert not np.allclose(witness.state, target) and not np.allclose(witness.state, -target)
    # Both quantum logical simulators start from same noiseless encoded logical
    # state preparation: ideal physical recovery above leaves that state
    # unchanged up to global phase. Time only repeated logical basis queries.
    a = ExactFrameSimulator(12, max_support=4096).run(gates)
    b = BatchFrameSimulator(12, max_support=4096).run(gates)
    idx = [rng.randrange(4096) for _ in range(128)]
    expected = o.basis_probabilities(idx)
    trials = []
    for j in range(3):
        t = time.perf_counter()
        u = [cyclo_to_exact(v.coeffs, v.exp) for v in (a.basis_probability(i) for i in idx)]
        old = time.perf_counter() - t
        t = time.perf_counter()
        v = [cyclo_to_exact(v.coeffs, v.exp) for v in b.basis_probabilities(idx)]
        new = time.perf_counter() - t
        assert u == v == expected
        trials.append({"old_seconds": old, "new_seconds": new})
    allnew = [cyclo_to_exact(v.coeffs, v.exp) for v in b.basis_probabilities(list(range(4096)))]
    assert allnew == o.basis_probabilities(range(4096))
    return {
        "schema": "apedp.vqc-r4-css12-logical-readout/v1",
        "physical_data_qubits": 64,
        "logical_qubits": 12,
        "code_masks_sha256": hashlib.sha256(
            json.dumps([code.sx, code.sz, code.lx, code.lz]).encode()
        ).hexdigest(),
        "source_sha256": {
            m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (code_module, sector_module, batch_module)
        },
        "ideal_syndrome_cases": panels,
        "undetected_logical_phase_control_detected": True,
        "logical_gates": gates,
        "readout_exact_full_basis": len(allnew),
        "matched_timing_queries_per_trial": len(idx),
        "trials": trials,
        "median_query_speedup": statistics.median(t["old_seconds"] for t in trials)
        / statistics.median(t["new_seconds"] for t in trials),
        "scope": "readout on abstract ideal-recovered logical state; does not accelerate physical error extraction/decoding or change distance, code capacity, real noise, circuit fault tolerance, or hardware",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    Path(a.output).write_text(json.dumps(run(), indent=2) + "\n")
