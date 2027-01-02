"""Discover discrete polynomial antiderivatives from samples.
Check the full coefficient identity P(x+1)-P(x)=x^d using exact rationals.
Run as a script to emit replayable certificates for degrees 0..15.
"""
from fractions import Fraction
from math import comb
import json


def discover(d: int) -> list[Fraction]:
    if type(d) is not int or not 0 <= d <= 15:
        raise ValueError("degree outside search budget")
    values = [0]
    for x in range(d + 1):
        values.append(values[-1] + x**d)
    basis = [Fraction(1)]
    coeff = [Fraction(0)] * len(values)
    step = 0
    while values:
        for i, weight in enumerate(basis):
            coeff[i] += weight * values[0]
        values = [b - a for a, b in zip(values, values[1:])]
        basis = [(a - step * b) / (step + 1) for a, b in
                 zip([Fraction(0)] + basis, basis + [Fraction(0)])]
        step += 1
    return coeff


def verify(d: int, coeff: list[Fraction]) -> bool:
    if type(d) is not int or not 0 <= d <= 15 or len(coeff) != d + 2:
        return False
    if any(type(c) is not Fraction for c in coeff) or coeff[0] != 0:
        return False
    return all(
        sum(comb(j, k) * coeff[j] for j in range(k + 1, len(coeff))) == int(k == d)
        for k in range(d + 1)
    )


if __name__ == "__main__":
    for degree in range(16):
        polynomial = discover(degree)
        if not verify(degree, polynomial):
            raise ArithmeticError("identity failed")
        for index in range(len(polynomial)):
            altered = polynomial.copy()
            altered[index] += Fraction(1, 10**30)
            if verify(degree, altered):
                raise ArithmeticError("corruption accepted")
        print(json.dumps({"degree": degree, "ascending": list(map(str, polynomial))}))
