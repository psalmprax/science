import Lean
namespace OmegaR10
theorem discoveredPolynomial (x y : Int) :
    ((x * ((x * ((y * (8 : Int)) + (5 : Int))) + ((8 : Int) * y))) + ((7 : Int) * y)) = (((((7 : Int) * y) + (((8 : Int) * x) * y)) + (((5 : Int) * x) * x)) + ((((8 : Int) * x) * x) * y)) := by
  grind

theorem sharedFactor (a b c d e : Bool) :
    Bool.xor (a && b && c) (a && d && e) =
    Bool.xor (a && b && Bool.xor c e) (a && Bool.xor b d && e) := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> decide
end OmegaR10
