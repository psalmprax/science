import pytest
from fractions import Fraction
from apedp_dyn.nexus_qwp_r14 import exact_signed,exact_basis_probabilities,verify_program,verify_journal

def test_independent_exact_reference():
    d=exact_signed([[(1,Fraction(1,4)),(3,Fraction(1,8))]],1)
    assert d==[Fraction(5,8),Fraction(1,8)]
    p=exact_basis_probabilities(1,[("H",0),("T",0),("H",0)])
    assert p==[((2,1,0,-1),2),((2,-1,0,1),2)]
    assert verify_program([3,1],dict(width=2,ops=[(0,1)],outputs=[2,0]))
    with pytest.raises(ValueError):verify_program([3,1],dict(width=2,ops=[(0,1)],outputs=[2,1]))
    with pytest.raises(ValueError):verify_journal(1,1,[],"bogus")
