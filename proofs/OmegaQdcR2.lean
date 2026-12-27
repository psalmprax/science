import Lean
namespace OmegaQdcR2

-- Coefficient tuple in Z[w]/(w^4+1); w-w^3 acts as sqrt(2).
structure C where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq

def root2 (x : C) : C := ⟨x.b - x.d, x.a + x.c, x.b + x.d, x.c - x.a⟩
def twice (x : C) : C := ⟨2*x.a,2*x.b,2*x.c,2*x.d⟩

theorem root2_square (x : C) : root2 (root2 x) = twice x := by
  cases x with
  | mk a b c d =>
    congr 1 <;> simp [root2, twice] <;> omega

def bit (b : Bool) : Nat := if b then 1 else 0

-- Controlled-S phase polynomial, exponent modulo eight.
theorem controlled_s : ∀ a b : Bool,
    (bit a + bit b + 7 * bit (xor a b)) % 8 = 2 * bit a * bit b := by decide

-- Switching the sign of a Pauli swaps eigenspaces; keep the global phase.
theorem signed_eigenphase : ∀ (k : Fin 8) (minus : Bool),
    (if minus then 0 else k.val) = (k.val + (8-k.val)*bit minus) % 8 := by decide

-- Cancellation of the compute phase in a compute / diagonal / inverse pair.
-- This is an abstract phase identity, not a proof of the concrete RCCX code.
theorem conjugate_phase : ∀ (r k : Fin 8) (value : Bool),
    (r.val + k.val * bit value + (8-r.val)) % 8 = (k.val*bit value) % 8 := by decide
end OmegaQdcR2
