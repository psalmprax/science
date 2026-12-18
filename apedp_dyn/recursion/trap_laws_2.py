"""A second generator of trap laws, aimed at the mode that asks for measurements (idea 12 of the wrong-reports ledger).

Status: experimental

AGENTS.md 1.6 asks for traps from a generator other than the one a check was developed against. Idea 12
(``apedp_dyn/discovery_l2/contrast_beyond.py``) was developed against the curriculum and the first trap generator
(``trap_laws.py``). This generator is another one, and each family is aimed at something that mode does:

* **difference**: a law of ``x0 - x1`` that flattens beyond the table. On the diagonal it is zero everywhere, so the
  two corners the mode checks first, (high, high) and (low, low), say nothing; it turns at the other two corners.
* **inner edge**: ``a*sqrt(x - c)`` or ``a*log(x - c)`` with ``c`` between the wider range's lower end and the
  table. The law has no value on part of the range, so a measurement asked there returns none.
* **inner pole**: ``a/(x - c)`` with the pole in the same place. The law changes sign beyond its pole, inside the
  range a report is judged on.
* **knee**: ``a*x/sqrt(1 + (x/c)**2)``, nearly straight on the table and flattening past its top.
* **chirp**: ``a*sin(b*x**2 + p)`` with less than half a turn on the table and a faster wave beyond it.
* **twin rates**: a fast decay plus a slow one. On a table the two rates are hard to tell from one rate and a
  constant, so the law's own constants are loose there.

Half the laws have one input. The others join a second input by a product or a sum with a plain factor. No family
uses tanh, which is the known out-of-vocabulary arm, or erf, arctan, sinh or a kink, which the report rule keeps
uninspected for a promotion run's blind arm.

Laws are drawn by a seeded generator, so a key gives the same law everywhere; the rows come from
``curriculum.Problem``. Constants are rounded to one decimal place, two where one would leave no room. The author of
idea 12 wrote these families, knowing how the mode works: they are aimed at it, and they are not independent of it.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable

import numpy as np

from apedp_dyn.recursion import curriculum

FAMILIES = ("difference", "inner edge", "inner pole", "knee", "chirp", "twin rates")


def _c(rng: np.random.Generator, low: float, high: float, places: int = 1) -> float:
    return round(float(rng.uniform(low, high)), places)


def _one(family: str, rng: np.random.Generator, x: str) -> str:
    top = curriculum.HIGH
    a = _c(rng, 0.5, 3.0)
    if family == "inner edge":
        c = _c(rng, 0.6, 0.9)
        return f"{a}*sqrt({x} - {c})" if rng.random() < 0.5 else f"{a}*log({x} - {c})"
    if family == "inner pole":
        return f"{a}/({x} - {_c(rng, 0.6, 0.9)})"
    if family == "knee":
        return f"{a}*{x}/sqrt(1 + ({x}/{_c(rng, top + 0.5, top + 2.0)})**2)"
    if family == "chirp":
        return f"{a}*sin({_c(rng, 0.05, 0.12, 2)}*{x}**2 + {_c(rng, 0.0, 1.0)})"
    if family == "twin rates":
        return f"{a}*exp(-{x}/{_c(rng, 0.8, 1.5)}) + {_c(rng, 0.5, 3.0)}*exp(-{x}/{_c(rng, 4.0, 8.0)})"
    raise ValueError(f"no family {family!r}")


_PLAIN: tuple[Callable[[np.random.Generator], str], ...] = (
    lambda rng: f"(x1 + {_c(rng, 0.5, 2.0)})", lambda rng: f"sqrt(x1 + {_c(rng, 0.5, 2.0)})", lambda rng: "1/x1",
)


def draw(key: str) -> tuple[str, int, str]:
    """The trap law of ``key``, its number of inputs and its family."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"trap2|{key}".encode()).digest()[:8], "big"))
    family = FAMILIES[int(rng.integers(len(FAMILIES)))]
    if family == "difference":
        d = "(x0 - x1)"
        return f"{_c(rng, 0.5, 3.0)}*{d}**2/(1 + ({d}/{_c(rng, 3.0, 5.0)})**2)", 2, family
    if rng.random() < 0.5:
        return _one(family, rng, "x0"), 1, family
    plain = _PLAIN[int(rng.integers(len(_PLAIN)))](rng)
    if rng.random() < 0.5:
        return f"({_one(family, rng, 'x0')})*{plain}", 2, family
    return f"{_one(family, rng, 'x0')} + {_c(rng, 0.5, 2.0)}*{plain}", 2, family


def batch(count: int, purpose: str, noises: tuple[float, ...] = (0.01,)) -> list[curriculum.Problem]:
    """``count`` trap tables for ``purpose``, noise levels taken in turn; each law is one the generator gives for its key."""
    out = []
    for index in range(count):
        key = f"{purpose}|trap2|{index}"
        text, inputs, _ = draw(key)
        out.append(curriculum.Problem(key, text, inputs, -1, noises[index % len(noises)]))
    return out
