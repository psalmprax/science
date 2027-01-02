"""Exact finite minimax certificates and adversarial overlap controls."""
from fractions import Fraction as F

import pytest

from apedp_dyn.discovery_l2.finite_query_certificate import minimax_certificate, outcome_masks


def _one_hot(n,radius=F(0)):
    return [[(F(i==j)-radius,F(i==j)+radius) for i in range(n)] for j in range(n)]


def test_one_hot_requires_n_minus_one_queries_in_worst_case():
    for n,d in ((5,4),(9,8),(13,12)):
        cert=minimax_certificate(_one_hot(n,F(1,10)))
        assert cert.worst_case==d
        assert cert.guaranteed_within_4==(d<=4)
        assert cert.guaranteed_within_8==(d<=8)
        assert cert.guaranteed_within_12==(d<=12)


def test_binary_code_has_four_query_certificate():
    queries=[[(F((i>>j)&1),F((i>>j)&1)) for i in range(16)] for j in range(4)]
    cert=minimax_certificate(queries)
    assert cert.worst_case==4


def test_closed_endpoint_overlap_is_adversarially_indistinguishable():
    assert outcome_masks([(F(0),F(1)),(F(1),F(2))])==(1,2,3)
    assert minimax_certificate(_one_hot(5,F(1,2))).worst_case is None
    assert minimax_certificate([[(F(0),F(0))]*6]*12).worst_case is None


def test_bad_intervals_and_shape_refused():
    with pytest.raises(ValueError):
        outcome_masks([(F(1),F(0))])
    with pytest.raises(ValueError):
        minimax_certificate([[(F(0),F(0))],[(F(1),F(1))]*2])
