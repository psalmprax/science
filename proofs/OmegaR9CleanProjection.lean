import Lean

namespace OmegaR9
-- Local Boolean laws underlying branchwise phase and clean-wire identities.
-- The full KMB proof is the separate exact scanner; these lemmas do not
-- authenticate its implementation or constitute an official score receipt.

theorem cleanControl (x : Bool) : Bool.xor x false = x := by
  cases x <;> decide

theorem equalSwapDifference (x : Bool) : Bool.xor x x = false := by
  cases x <;> decide

theorem guardedCleanup (g x : Bool) :
    Bool.xor x (g && x) = (x && !g) := by
  cases g <;> cases x <;> decide

theorem projectedPhase (m x y : Bool) :
    (m && Bool.xor x y) = Bool.xor (m && x) (m && y) := by
  cases m <;> cases x <;> cases y <;> decide

-- Dirty target X-basis measurement: (-1)^(m*(z xor f))
-- factors into original target phase and the product phase.
theorem dirtyMeasurementPhase (m z f : Bool) :
    (m && Bool.xor z f) = Bool.xor (m && z) (m && f) := by
  cases m <;> cases z <;> cases f <;> decide

theorem forwardReverse (x y : Bool) :
    Bool.xor (Bool.xor x y) y = x := by
  cases x <;> cases y <;> decide

end OmegaR9
