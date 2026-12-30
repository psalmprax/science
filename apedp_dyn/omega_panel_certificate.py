"""Independent exhaustive verification of finite experiment panels."""

from itertools import combinations


def verify_panel(hypotheses, probes, result):
    ps = list(combinations(hypotheses, 2))

    def separates(subset):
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
        winner != (result["cost"], tuple(result["selected"]))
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
