"""Every result archive in benchmarks/ has a provenance note naming its current bytes (decision D-53).

An archive whose bytes change while its note stays the same is a result whose provenance no one
has checked. Held-back data is never opened, read or hashed: names are filtered before any file is.
"""

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES = {
    "benchmarks/geometric_laws.zip": "docs/GEOMETRIC_LAWS_ARCHIVE.md",
}


def _archives() -> list[str]:
    found = []
    for directory, subdirectories, files in os.walk(ROOT / "benchmarks"):
        subdirectories[:] = [d for d in subdirectories if not d.startswith("panel_holdout")]
        for name in files:
            if name.startswith("panel_holdout") or not name.endswith(".zip"):
                continue
            found.append((Path(directory) / name).relative_to(ROOT).as_posix())
    return sorted(found)


def test_every_benchmark_archive_has_a_provenance_note():
    assert _archives() == sorted(NOTES)


def test_each_note_names_the_archive_bytes():
    for archive, note in NOTES.items():
        digest = hashlib.sha256((ROOT / archive).read_bytes()).hexdigest()
        text = (ROOT / note).read_text(encoding="utf-8")
        assert digest in text, f"{note} does not name the current sha256 of {archive} ({digest})"
