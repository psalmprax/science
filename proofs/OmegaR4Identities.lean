import Std
namespace OmegaR4

-- Unit derivative exchange; an omitted coordinate is x xor r.
theorem unitPivot (x r : Bool) : ((x != r) != r) = x := by
  cases x <;> cases r <;> decide

-- Polar elimination in characteristic two. The residual product is a
-- product of the two remaining linear parities.
theorem polarPair (a b x y : Bool) :
    (((a != y) && (b != x)) != (y && x)) =
      (((a && b) != (a && x)) != (y && b)) := by
  cases a <;> cases b <;> cases x <;> cases y <;> decide

-- A common quadratic product can be applied once and fanned out by
-- conjugating a controlled XOR, for arbitrary target values.
theorem sharedProduct (u v a b : Bool) :
    (((v != u) != (u != (a && b))) = (v != (a && b))) := by
  cases u <;> cases v <;> cases a <;> cases b <;> decide

-- HMR conditional diagonal phase on a virtual XOR expression.
theorem measurementPhase (r u v : Bool) :
    (r && (u != v)) = ((r && u) != (r && v)) := by
  cases r <;> cases u <;> cases v <;> decide

-- Forward and reverse update cancel without materializing the product.
theorem carryUncompute (x a b : Bool) :
    ((x != (a && b)) != (a && b)) = x := by
  cases x <;> cases a <;> cases b <;> decide

end OmegaR4
