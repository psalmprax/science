import Lean
namespace OmegaQdcR3

def bit (b : Bool) : Nat := if b then 1 else 0

def parity4 (m : Fin 16) (a b c d : Bool) : Bool :=
  xor (xor (m.val.testBit 0 && a) (m.val.testBit 1 && b))
      (xor (m.val.testBit 2 && c) (m.val.testBit 3 && d))

def paritySum (a b c d : Bool) : Nat :=
  (List.finRange 16).foldl (fun acc m => acc + bit (parity4 m a b c d)) 0

-- All nonzero parities of four independent forms sum to 0 modulo eight.
-- The zero mask included in the enumeration contributes zero.
theorem rank_four_zero : ∀ a b c d : Bool, paritySum a b c d % 8 = 0 := by decide

-- The quadratic path term is expressible as a sum of affine parities mod four.
theorem path_cross : ∀ a b : Bool,
    (bit a + bit b + 3 * bit (xor a b)) % 4 = 2 * bit a * bit b := by decide

-- HMR phase change when the measured computational value is toggled by d.
theorem measurement_phase_delta : ∀ v d m : Bool,
    xor (m && v) (m && xor v d) = (m && d) := by decide

-- Signed Clifford case used for odd quadratic elimination:
-- (1+i)*( -i )=1-i and (1-i)*i=1+i.
structure Gaussian where
  re : Int
  im : Int
  deriving DecidableEq

def mul (a b : Gaussian) : Gaussian := ⟨a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re⟩
theorem odd_sum_positive : mul ⟨1,1⟩ ⟨0,-1⟩ = ⟨1,-1⟩ := by decide
theorem odd_sum_negative : mul ⟨1,-1⟩ ⟨0,1⟩ = ⟨1,1⟩ := by decide
end OmegaQdcR3
