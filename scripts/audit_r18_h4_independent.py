#!/usr/bin/env python
"""Replay the fixed independent numerical audit on the exact R18 H4 receipts."""
import argparse
import json
from pathlib import Path

from apedp_dyn.independent_equation_audit import run


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    result=run(root)
    args.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps(result["summary"],indent=2,sort_keys=True))


if __name__=="__main__":
    main()
