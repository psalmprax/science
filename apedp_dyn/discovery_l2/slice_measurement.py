"""One input at a time: measurements that let a reader of one-input laws say how a law of several inputs depends on each.

Status: experimental

**Not in force.** Nothing calls it but its tests.

**Why.** The differential-form proposer reads one input only. Where inputs can be
set (a simulator, an experiment), an experimentalist varies one factor at a time and
holds the others fixed; along such a line a law of several inputs is a law of one,
and the proposer can name its family: a power of ``x1``, an exponential in ``x2``.
``slice_plan`` lays out those lines through a base point; ``read_slices`` measures
them with the caller's function and reads each with the proposer.

**What it does not do.** It does not assemble the law. How the per-input families
combine (a product, a sum, something inside a function of both) is not visible
along lines through one point; two base points that give the same family with
different constants say the input interacts with the others. The readings are
hints for a search, and what is proposed from them goes to confirmation like any
other proposal. Rows measured here are new rows: they may only be used where the
route's ledgers allow new measurements, never as a confirmation holdout's
replacement (AGENTS.md 1.2).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.proposers.differential_form import DifferentialFormProposer

ROWS_PER_SLICE = 200      #: rows measured along each line: the proposer needs at least 30, and more for noise


@dataclass(frozen=True)
class Slice:
    variable: str              #: the input that varies along this line
    points: np.ndarray         #: rows by inputs, in the order of ``names``
    names: tuple[str, ...]


def slice_plan(box: Mapping[str, tuple[float, float]], base: Mapping[str, float] | None = None,
               rows: int = ROWS_PER_SLICE, seed: int = 0) -> list[Slice]:
    """One line per input through ``base`` (the box's centre if not given), rows drawn uniformly along it."""
    names = tuple(box)
    centre = {n: (lo + hi) / 2 for n, (lo, hi) in box.items()}
    point = {**centre, **(dict(base) if base else {})}
    rng = np.random.default_rng(seed)
    plan = []
    for i, name in enumerate(names):
        lo, hi = box[name]
        values = np.sort(rng.uniform(lo, hi, rows))
        pts: np.ndarray = np.tile([point[n] for n in names], (rows, 1)).astype(float)
        pts[:, i] = values
        plan.append(Slice(name, pts, names))
    return plan


def read_slices(measure: Callable[[np.ndarray], np.ndarray], plan: Sequence[Slice],
                precision: float | None = None, proposals: int = 3) -> dict[str, list[dict[str, Any]]]:
    """Measure every line and read it with the differential-form proposer: per input, its leading formulas."""
    out: dict[str, list[dict[str, Any]]] = {}
    for line in plan:
        values = np.asarray(measure(line.points), dtype=float)
        frame = pd.DataFrame({line.variable: line.points[:, line.names.index(line.variable)], "target": values})
        proposer = DifferentialFormProposer(proposals=proposals)
        found = proposer.fit_and_propose(frame, "target", precision=precision)
        out[line.variable] = [{"formula": p.formula, "exact": bool(p.metadata.get("exact")),
                               "class": p.metadata.get("class"), "terms": p.metadata.get("terms")} for p in found]
    return out


def describe(readings: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """The readings in sentences a person can act on."""
    lines = []
    for name, found in readings.items():
        if not found:
            lines.append(f"{name}: no equation of one input fits along its line")
            continue
        first = found[0]
        how = "exactly" if first["exact"] else "approximately"
        lines.append(f"{name}: {how} {first['formula']} ({first['class']}), others held fixed")
    return "\n".join(lines)


def as_frame(line: Slice, values: np.ndarray) -> pd.DataFrame:
    """A measured line as a table of all inputs and the target (for the route's ledgers)."""
    frame = pd.DataFrame(line.points, columns=list(line.names))
    frame["target"] = values
    return frame
