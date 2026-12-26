import Lean

-- Boolean identities used in the branchwise measurement-cleanup certificate.
-- Run with the pinned Lean toolchain; this file is not a kernel receipt.
namespace OmegaR7

theorem scalarPhaseCancellation (m a b : Bool) :
    Bool.xor (m && (a && b)) ((m && a) && b) = false := by
  cases m <;> cases a <;> cases b <;> decide

theorem distributeMeasurement (m₀ m₁ a b : Bool) :
    (Bool.xor m₀ m₁ && (a && b)) =
    Bool.xor (m₀ && (a && b)) (m₁ && (a && b)) := by
  cases m₀ <;> cases m₁ <;> cases a <;> cases b <;> decide

theorem phaseXorCancellation (x y : Bool) :
    Bool.xor (Bool.xor x y) y = x := by
  cases x <;> cases y <;> decide

end OmegaR7
