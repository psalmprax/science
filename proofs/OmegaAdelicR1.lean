import Lean
namespace OmegaAdelicR1

-- Finite analogue identities only, not a reconstruction of the source theory.
theorem product_carry_mod_two : ∀ a b : Fin 2,
    ((a.val + b.val) / 2) % 2 = a.val * b.val := by decide
theorem squaring_xor : ∀ a b : Bool, (xor a b && xor a b) = xor (a && a) (b && b) := by decide
theorem cancellation : ∀ a b c : Bool, xor (xor c (a && b)) (a && b) = c := by decide
theorem shared_toggle : ∀ a b c t : Bool,
    xor t ((xor a b) && c) = xor (xor t (a && c)) (b && c) := by decide

-- This is the ring congruence uniqueness step used in the residue checker:
-- a nonnegative difference strictly below a modulus, divisible by it, is zero.
theorem bounded_residue_zero (a m : Nat) (h : a < m) (z : a % m = 0) : a = 0 := by
  rw [Nat.mod_eq_of_lt h] at z
  exact z
end OmegaAdelicR1
