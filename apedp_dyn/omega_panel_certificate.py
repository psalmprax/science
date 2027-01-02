"""Independent exhaustive verification of finite experiment panels."""

from collections.abc import Iterable, Sequence
from itertools import combinations
from typing import TypedDict


class Probe(TypedDict):
    intervals: dict[str, tuple[float, float]]
    cost: float


class Panel(TypedDict):
    cost: float
    selected: list[int]
    unseparable: list[tuple[str, str]]
    distinguished: int


def verify_panel(
    hypotheses: Sequence[str], probes: Sequence[Probe], result: Panel
) -> dict[str, str | int | float]:
    ps = list(combinations(hypotheses, 2))

    def separates(subset: Iterable[int]) -> set[tuple[str, str]]:
        return {
            p
            for p in ps
            if any(
                max(probes[i]["intervals"][p[0]][0], probes[i]["intervals"][p[1]][0])
                > min(probes[i]["intervals"][p[0]][1], probes[i]["intervals"][p[1]][1])
                for i in subset
            )
        }

    target = separates(range(len(probes)))
    winner = None
    for n in range(len(probes) + 1):
        for ids in combinations(range(len(probes)), n):
            if separates(ids) == target:
                x = (sum(probes[i]["cost"] for i in ids), ids)
                if winner is None or x < winner:
                    winner = x
    if (
        winner is None
        or winner != (result["cost"], tuple(result["selected"]))
        or set(map(tuple, result["unseparable"])) != set(ps) - target
        or result["distinguished"] != len(target)
    ):
        raise ValueError("panel certificate")
    return {
        "status": "EXACT_FINITE_PANEL_OPTIMUM",
        "subsets": 2 ** len(probes),
        "pairs": len(ps),
        "cost": winner[0],
        "unseparable": len(ps) - len(target),
    }
