"""Emit Lean theorems directly from the discovered rational coefficients."""
from math import lcm

from r21_discrete_identities import discover


def emit(d: int) -> None:
    coefficients = discover(d)
    scale = lcm(*(c.denominator for c in coefficients))
    terms = [f"({int(c * scale)}) * x^{i}" for i, c in enumerate(coefficients) if c]
    print(f"def p{d} (x : Int) : Int := " + " + ".join(terms))
    print(f"theorem delta{d} (x : Int) : p{d} (x + 1) - p{d} x = {scale} * x^{d} := by")
    print(f"  unfold p{d}")
    print("  grind")
    print(f"theorem zero{d} : p{d} 0 = 0 := by decide")
    print(f"#print axioms delta{d}")


if __name__ == "__main__":
    print("import Std")
    for degree in range(16):
        emit(degree)
