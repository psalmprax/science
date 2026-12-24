"""Exact computational number theory toolkit for symbolic discovery and probing.

Status: experimental

Provides three targeted, zero-math-washing computational number theory tools:
- ``modular_linalg``: multi-prime F_p linear algebra, CRT lifting, Wang rational
  reconstruction, unconditionally verified exact rational rank/nullspace/solve
  certificates, and exact integer Hermite/Smith Normal Forms (HNF/SNF).
- ``lll_pslq``: exact integer/rational LLL lattice basis reduction, high-precision
  integer-relation detection, exact transcendental constant identification, and
  interval-ODE conservation-law discovery.
- ``low_discrepancy``: Korobov rank-1 lattice rules, Kronecker Weyl irrational
  rotations (generalized golden ratio R_d), Halton sequences, and exact 2D star
  discrepancy measurement.
"""
from __future__ import annotations

from apedp_dyn.exact_nt.lll_pslq import (
    IntegerRelationResult,
    ODEConservationResult,
    discover_ode_conservation_law,
    find_integer_relation,
    identify_transcendental_constant,
    lll_reduce,
)
from apedp_dyn.exact_nt.low_discrepancy import (
    halton_sequence,
    korobov_lattice,
    kronecker_sequence,
    star_discrepancy_2d,
)
from apedp_dyn.exact_nt.modular_linalg import (
    PRIMES_31BIT,
    HNFResult,
    ModularRankCertificate,
    ModularSolveCertificate,
    SNFResult,
    crt_combine,
    exact_modular_rank_and_nullspace,
    exact_modular_solve,
    hermite_normal_form,
    integer_scaling_kernel,
    mod_rref,
    rational_reconstruct,
    smith_normal_form,
)

__all__ = [
    "PRIMES_31BIT",
    "HNFResult",
    "IntegerRelationResult",
    "ModularRankCertificate",
    "ModularSolveCertificate",
    "ODEConservationResult",
    "SNFResult",
    "crt_combine",
    "discover_ode_conservation_law",
    "exact_modular_rank_and_nullspace",
    "exact_modular_solve",
    "find_integer_relation",
    "halton_sequence",
    "hermite_normal_form",
    "identify_transcendental_constant",
    "integer_scaling_kernel",
    "korobov_lattice",
    "kronecker_sequence",
    "lll_reduce",
    "mod_rref",
    "rational_reconstruct",
    "smith_normal_form",
    "star_discrepancy_2d",
]
