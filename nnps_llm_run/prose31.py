"""Study 31's test set: Microsoft's PROSE benchmarks, Transformation.Text (github.com/microsoft/prose-benchmarks, commit
8e3349a, MIT licence; the README asks users not to redistribute the data, so no task text goes into this repository).

Every task's examples are read in file order; an example whose output or any input is not a string is dropped; the
first 3 examples left are the training examples and the rest are held out (their inputs are given to every arm, as a
spreadsheet column gives them; their outputs only to the scoring). A task with fewer than 4 examples left has no
held-out examples.

    python3 prose31.py manifest     -> the SHA-256 of every spec.json and meta.json, and of the list (no content shown)
"""
import hashlib
import json
import os
import sys

ROOT = os.environ.get("NNPS_PROSE", "/home/claude/microsoft/prose-benchmarks/Transformation.Text")
N_TRAIN = 3


def names():
    return sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))


def load():
    out = []
    for d in names():
        spec = json.load(open(os.path.join(ROOT, d, "spec.json"), encoding="utf-8-sig"))
        meta = json.load(open(os.path.join(ROOT, d, "meta.json"), encoding="utf-8-sig"))
        ex = [e for e in spec.get("Examples", [])
              if isinstance(e.get("Output"), str) and isinstance(e.get("Input"), list) and e["Input"] and all(isinstance(x, str) for x in e["Input"])]
        ex = [e for e in ex if len(e["Input"]) == len(ex[0]["Input"])]
        tr, te = ex[:N_TRAIN], ex[N_TRAIN:]
        out.append({"name": d, "features": meta.get("Features", []), "synthetic": meta.get("Synthetic"),
                    "train_in": [list(e["Input"]) for e in tr], "train_out": [e["Output"] for e in tr],
                    "test_in": [list(e["Input"]) for e in te], "test_out": [e["Output"] for e in te]})
    return out


def manifest():
    files = {}
    for d in names():
        for f in ("spec.json", "meta.json"):
            files[f"{d}/{f}"] = hashlib.sha256(open(os.path.join(ROOT, d, f), "rb").read()).hexdigest()
    whole = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"tasks": len(names()), "files": len(files), "sha256 of the list": whole}, files


if __name__ == "__main__":
    if sys.argv[1] == "manifest":
        m, files = manifest()
        print(json.dumps(m, indent=1))
