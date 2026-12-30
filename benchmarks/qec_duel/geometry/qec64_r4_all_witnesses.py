"""Apply the exact low-weight witness lower bound to every adaptive finalist."""

import argparse
import concurrent.futures
import hashlib
import json
import tempfile
from pathlib import Path

from qec64_r4_witness_lower import run


def all_rows(source):
    raw = source.read_bytes()
    doc = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()

    def check(row):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "candidate.json"
            p.write_text(json.dumps({"best": row}, sort_keys=True))
            data = run(p)
        print(
            row["mask"],
            data["combined_failure_lower"],
            data["strictly_worse_than_incumbent_even_optimal_decoder"],
            flush=True,
        )
        return data

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        out = list(pool.map(check, doc["direct_results"]))
    return {
        "schema": "apedp.qec64-r4-adaptive-witnesses/v1",
        "source_receipt_sha256": digest,
        "candidate_count": len(out),
        "strict_losses": sum(x["strictly_worse_than_incumbent_even_optimal_decoder"] for x in out),
        "rows": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(all_rows(a.source), indent=2) + "\n")
