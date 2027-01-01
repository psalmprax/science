"""Bounded local official-source DQI confidence panel; no submissions.

The pinned source is run unchanged except omission of its diagnostic
reaction_depth calculation, which materializes tens of millions of operations.
Gate semantics, seed derivation, scoring and confidence threshold remain
identical. The official PyPI wheel is separately pinned, not the historical
competition simulator. This is a local panel, not official verification.
"""

import argparse
import hashlib
import json
import resource
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFIER = (
    ROOT
    / "apedp_dyn/sandbox/google-verifiable-quantum-circuit-compilation/verifiers/dqi/verify_submission_dqi.py"
)
VERIFIER_SHA = "f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65"
RUNTIME_SHA = "d965e0ad42e7e3a147d4b28d6971a517f772dd79795cfc364be2fe9ffe3a7b80"


def sha(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def run(path, expected_sha, shots, *, disk_canonical=False):
    if shots not in (2048, 4096):
        raise ValueError("fixed bounded panels only")
    if sha(path) != expected_sha or sha(VERIFIER) != VERIFIER_SHA:
        raise ValueError("source circuit or verifier digest")
    resource.setrlimit(resource.RLIMIT_AS, (2500 * 1024**2, 2500 * 1024**2))
    import kickmix as km

    if sha(km.__file__) != RUNTIME_SHA:
        raise ValueError("unexpected runtime digest")
    source = VERIFIER.read_text()
    old = "'reaction_depth': circuit.reaction_depth(),"
    new = "'reaction_depth': None,  # bounded local diagnostic deliberately omitted"
    if source.count(old) != 1:
        raise ValueError("diagnostic substitution mismatch")
    patched = source.replace(old, new)
    hash_substitution = None
    if disk_canonical:
        old_hash = "    buf = io.BytesIO()\n    circuit.to_file(buf, format='kmb')\n    return hashlib.sha256(buf.getvalue()).hexdigest()"
        new_hash = """    with _axiom_tempfile.TemporaryDirectory(dir=_axiom_tempdir) as d:
        path = _axiom_path(d) / 'canonical.kmb'
        circuit.to_file(path, format='kmb')
        with path.open('rb') as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b''):
                digest.update(chunk)
            return digest.hexdigest()"""
        if patched.count(old_hash) != 1:
            raise ValueError("canonical hash substitution mismatch")
        patched = patched.replace(old_hash, new_hash)
        hash_substitution = {
            "replaced": old_hash,
            "with": new_hash,
            "semantics": "same canonical KMB bytes hashed in disk-backed stream",
        }
    # This is the already tracked, hash-pinned official verifier source,
    # not a script taken from the competitor dataset.
    name = "_apedp_pinned_dqi_panel"
    v = types.ModuleType(name)
    v.__file__ = str(VERIFIER)
    sys.modules[name] = v
    v._axiom_tempfile = tempfile
    v._axiom_tempdir = str(ROOT.parent)
    v._axiom_path = Path
    exec(compile(patched, str(VERIFIER), "exec"), v.__dict__)
    c = km.Circuit.from_file(str(path), format="kmb")
    spec = v.ProblemSpecDQI.benchmark_instance(num_shots=shots)
    start = time.monotonic()
    report = v.verify(c, spec, batch_size=256, max_workers=1)
    if report["circuit_sha256"] != expected_sha:
        raise ValueError("canonical circuit digest mismatch")
    return {
        "status": "BOUNDED_LOCAL_CONFIDENCE_PANEL",
        "official_verifier_pass": False,
        "source_verifier_sha256": VERIFIER_SHA,
        "patched_verifier_sha256": hashlib.sha256(patched.encode()).hexdigest(),
        "diagnostic_only_substitution": {"replaced": old, "with": new},
        "canonical_hash_substitution": hash_substitution,
        "runtime": "official PyPI kickmix 1.0.0, not historical competition simulator",
        "runtime_extension_sha256": RUNTIME_SHA,
        "workers": 1,
        "batch_size": 256,
        "default_salt": True,
        "elapsed_seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "local_report": report,
        "scope": "external competitor baseline; score is bounded local sample only; neither our source nor official leaderboard score",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("sha")
    p.add_argument("--shots", type=int, default=2048)
    p.add_argument("--disk-canonical", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            run(a.path, a.sha, a.shots, disk_canonical=a.disk_canonical), indent=2, sort_keys=True
        )
    )
