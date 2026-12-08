"""Validate a MOSAIC-X JSONL search trace and reconstruct its candidate pool.

Exit codes:
  0: structurally valid, complete trace
  2: invalid trace or input/JSON error
  3: structurally valid but incomplete/interrupted trace

The event hash chain detects accidental edits but is not an external signature
or immutable checkpoint; archive the final report and file hash independently
when an external evidence checkpoint is required.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apedp_dyn.discovery_l2.search_trace import audit_search_trace  # noqa: E402


def _read_events(path: Path) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(event, dict):
                raise ValueError(f"{path}:{line_number}: trace event must be a JSON object")
            events.append(event)
    return events


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="path to a JSONL trace file")
    args = parser.parse_args(argv)
    try:
        events = _read_events(args.trace)
        report = audit_search_trace(events)
    except (OSError, UnicodeError, ValueError) as exc:
        print(json.dumps({"status": "INVALID", "valid": False, "complete": False, "error": str(exc)}))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] == "VALID_COMPLETE":
        return 0
    if report["status"] == "VALID_INCOMPLETE":
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
