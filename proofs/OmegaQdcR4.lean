import Lean
namespace OmegaQdcR4

-- A virtual XOR accumulator remains represented after an invertible toggle.
theorem inverse_toggle : ∀ a d : Bool, xor (xor a d) d = a := by decide
theorem distributed_toggle : ∀ a b d : Bool,
    xor (a && xor b d) (a && b) = (a && d) := by decide
-- A dependence q=a xor b can be decomputed to zero and recomputed exactly.
theorem projection_zero : ∀ a b : Bool, xor (xor (xor a b) a) b = false := by decide
theorem projection_identity : ∀ q a b : Bool,
    xor (xor (xor (xor q a) b) b) a = q := by decide
-- Shared subproduct is equivalent in every arbitrary-target XOR branch.
theorem shared_product : ∀ a b c d t : Bool,
    xor t (xor (a && b && c) (a && b && d)) =
      xor t ((a && b) && xor c d) := by decide
end OmegaQdcR4
