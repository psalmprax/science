#!/usr/bin/env python
"""Development only: exact pre-existing fresh controls, new rank-only policy."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from typing import Any

from eval_shape_candidates import fresh, fresh_projected, summary


def run(payload: tuple[dict[str,Any],bool,bool]) -> dict[str,Any]:
    old,projected,projected_only=payload
    index=int(old["key"].rsplit("|",1)[1])
    additions=[] if projected_only and not projected else old["added"]
    result=(fresh_projected if projected else fresh)(index,True,additions)
    if old["H4"]!=result["H4"] or additions!=result["added"]:
        raise ValueError("unmatched control or candidate records")
    return result


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--r1",type=Path,required=True)
    p.add_argument("--r2",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--projected-only",action="store_true")
    a=p.parse_args()
    output={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for name,path,projected in (("one",a.r1,False),("two",a.r2,True)):
            prior=json.loads(path.read_text())["sets"]["fresh"]["rows"]
            rows=list(pool.map(run,[(q,projected,a.projected_only) for q in prior],chunksize=1))
            output[name]={"summary":summary(rows),"rows":rows}
            print(name,output[name]["summary"],flush=True)
    a.out.write_text(json.dumps(output,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
