/-!
# Soundness of Directed-Rounding Interval Arithmetic, Order-3 Lohner Enclosures,
# Minimax Alpha-Beta Pruning, Fresh-Ancilla Referees, and Exact Modular Certificates

Pure Core Lean 4.24.0 proofs (zero Mathlib, zero `sorry`, zero custom axioms)
verifying the core mathematical invariants behind:
1. `apedp_dyn/interval_ode/interval_math.py` (fixed-point outward rounding `S > 0`)
2. `apedp_dyn/interval_ode/compiler.py` (order-3 iterated-integral Lohner matrix unfolding & intersection)
3. `apedp_dyn/interval_ode/experiment_compiler.py` & `axiom-gtc` (`optimal_resolution.py`) minimax alpha-beta pruning
4. `apedp_dyn/discovery_loop/referee.py` (fresh-ancilla contamination refusal & multi-rival Bonferroni bound)
5. `apedp_dyn/exact_nt/modular_linalg.py` (1-prime rank certificate, CRT uniqueness, exact residual verifier)
-/

namespace ApedpChecked
namespace IntervalOdeReferee

/-! ## 1. Exact Directed-Rounding Fixed-Point Interval Arithmetic -/

/-- Fixed-point integer interval `[lo, hi]` representing `[lo / S, hi / S]`. -/
structure IV where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

def IV.valid (iv : IV) : Prop := iv.lo ≤ iv.hi
def IV.mem (x : Int) (iv : IV) : Prop := iv.lo ≤ x ∧ x ≤ iv.hi
def IV.contains (outer inner : IV) : Prop := outer.lo ≤ inner.lo ∧ inner.hi ≤ outer.hi

def IV.add (a b : IV) : IV := ⟨a.lo + b.lo, a.hi + b.hi⟩
def IV.neg (a : IV) : IV := ⟨-a.hi, -a.lo⟩
def IV.sub (a b : IV) : IV := IV.add a (IV.neg b)
def IV.intersect (a b : IV) : IV := ⟨max a.lo b.lo, min a.hi b.hi⟩

/-- Exact floor division matching Python `n // S` for `S > 0` (`Int.ediv` equals floor div for `S > 0`). -/
def floorDiv (n S : Int) : Int := n / S

/-- Exact ceiling division matching Python `-((-n) // S)` for `S > 0`. -/
def ceilDiv (n S : Int) : Int := -((-n) / S)

def min4 (a b c d : Int) : Int := min (min a b) (min c d)
def max4 (a b c d : Int) : Int := max (max a b) (max c d)

/-- Directed-rounding fixed-point multiplication matching `interval_math.mul`. -/
def IV.mulScaled (S : Int) (a b : IV) : IV :=
  let p1 := a.lo * b.lo
  let p2 := a.lo * b.hi
  let p3 := a.hi * b.lo
  let p4 := a.hi * b.hi
  ⟨floorDiv (min4 p1 p2 p3 p4) S, ceilDiv (max4 p1 p2 p3 p4) S⟩

/-- Directed-rounding fixed-point reciprocal matching `interval_math.inv`. -/
def IV.invScaled (S : Int) (a : IV) : IV :=
  ⟨floorDiv (S * S) a.hi, ceilDiv (S * S) a.lo⟩

theorem iv_mem_refl (x : Int) : IV.mem x ⟨x, x⟩ := by
  exact ⟨Int.le_refl x, Int.le_refl x⟩

theorem iv_contains_trans {a b c : IV} (h1 : IV.contains a b) (h2 : IV.contains b c) :
    IV.contains a c := by
  exact ⟨Int.le_trans h1.1 h2.1, Int.le_trans h2.2 h1.2⟩

theorem iv_mem_of_contains {outer inner : IV} {x : Int}
    (hc : IV.contains outer inner) (hm : IV.mem x inner) : IV.mem x outer := by
  exact ⟨Int.le_trans hc.1 hm.1, Int.le_trans hm.2 hc.2⟩

theorem iv_add_sound {a b : IV} {x y : Int} (hx : IV.mem x a) (hy : IV.mem y b) :
    IV.mem (x + y) (IV.add a b) := by
  simp only [IV.mem, IV.add] at hx hy ⊢
  omega

theorem iv_neg_sound {a : IV} {x : Int} (hx : IV.mem x a) :
    IV.mem (-x) (IV.neg a) := by
  simp only [IV.mem, IV.neg] at hx ⊢
  omega

theorem iv_sub_sound {a b : IV} {x y : Int} (hx : IV.mem x a) (hy : IV.mem y b) :
    IV.mem (x - y) (IV.sub a b) := by
  simp only [IV.mem, IV.sub, IV.add, IV.neg] at hx hy ⊢
  omega

theorem iv_intersect_sound {a b : IV} {x : Int} (ha : IV.mem x a) (hb : IV.mem x b) :
    IV.mem x (IV.intersect a b) := by
  simp only [IV.mem, IV.intersect] at ha hb ⊢
  omega

theorem floorDiv_mul_le {n S : Int} (hS : 0 < S) : floorDiv n S * S ≤ n := by
  unfold floorDiv
  have h1 : S * (n / S) + n % S = n := Int.mul_ediv_add_emod n S
  have h2 : 0 ≤ n % S := Int.emod_nonneg n (Int.ne_of_gt hS)
  have h3 : (n / S) * S = S * (n / S) := Int.mul_comm _ _
  omega

theorem le_ceilDiv_mul {n S : Int} (hS : 0 < S) : n ≤ ceilDiv n S * S := by
  unfold ceilDiv
  have h := floorDiv_mul_le (n := -n) hS
  unfold floorDiv at h
  have hneg : (-((-n) / S)) * S = -(((-n) / S) * S) := Int.neg_mul _ _
  omega

theorem floorDiv_le_ceilDiv {lo hi S : Int} (hS : 0 < S) (hle : lo ≤ hi) :
    floorDiv lo S ≤ ceilDiv hi S := by
  have h1 : floorDiv lo S * S ≤ lo := floorDiv_mul_le hS
  have h2 : hi ≤ ceilDiv hi S * S := le_ceilDiv_mul hS
  have h3 : floorDiv lo S * S ≤ ceilDiv hi S * S := Int.le_trans h1 (Int.le_trans hle h2)
  exact Int.le_of_mul_le_mul_right h3 hS

private theorem mul_mem_corners_lo {a0 a1 b0 b1 x y : Int}
    (hx0 : a0 ≤ x) (hx1 : x ≤ a1) (hy0 : b0 ≤ y) (hy1 : y ≤ b1) :
    min4 (a0 * b0) (a0 * b1) (a1 * b0) (a1 * b1) ≤ x * y := by
  have h1 : 0 ≤ (x - a0) := by omega
  have h2 : 0 ≤ (a1 - x) := by omega
  have h3 : 0 ≤ (y - b0) := by omega
  have h4 : 0 ≤ (b1 - y) := by omega
  have m1 : a0 * y ≤ x * y ∨ a1 * y ≤ x * y := by
    by_cases hy : 0 ≤ y
    · left; exact Int.mul_le_mul_of_nonneg_right hx0 hy
    · right
      have hy' : 0 ≤ -y := by omega
      have := Int.mul_le_mul_of_nonneg_right hx1 hy'
      simp only [Int.mul_neg] at this
      omega
  have ha0 : min (a0 * b0) (a0 * b1) ≤ a0 * y := by
    by_cases ha : 0 ≤ a0
    · exact Int.le_trans (Int.min_le_left _ _) (Int.mul_le_mul_of_nonneg_left hy0 ha)
    · have ha' : 0 ≤ -a0 := by omega
      have := Int.mul_le_mul_of_nonneg_left hy1 ha'
      simp only [Int.neg_mul] at this
      exact Int.le_trans (Int.min_le_right _ _) (by omega)
  have ha1 : min (a1 * b0) (a1 * b1) ≤ a1 * y := by
    by_cases ha : 0 ≤ a1
    · exact Int.le_trans (Int.min_le_left _ _) (Int.mul_le_mul_of_nonneg_left hy0 ha)
    · have ha' : 0 ≤ -a1 := by omega
      have := Int.mul_le_mul_of_nonneg_left hy1 ha'
      simp only [Int.neg_mul] at this
      exact Int.le_trans (Int.min_le_right _ _) (by omega)
  unfold min4
  cases m1 with
  | inl h => exact Int.le_trans (Int.min_le_left _ _) (Int.le_trans ha0 h)
  | inr h => exact Int.le_trans (Int.min_le_right _ _) (Int.le_trans ha1 h)

private theorem mul_mem_corners_hi {a0 a1 b0 b1 x y : Int}
    (hx0 : a0 ≤ x) (hx1 : x ≤ a1) (hy0 : b0 ≤ y) (hy1 : y ≤ b1) :
    x * y ≤ max4 (a0 * b0) (a0 * b1) (a1 * b0) (a1 * b1) := by
  have m1 : x * y ≤ a0 * y ∨ x * y ≤ a1 * y := by
    by_cases hy : 0 ≤ y
    · right; exact Int.mul_le_mul_of_nonneg_right hx1 hy
    · left
      have hy' : 0 ≤ -y := by omega
      have := Int.mul_le_mul_of_nonneg_right hx0 hy'
      simp only [Int.mul_neg] at this
      omega
  have ha0 : a0 * y ≤ max (a0 * b0) (a0 * b1) := by
    by_cases ha : 0 ≤ a0
    · exact Int.le_trans (Int.mul_le_mul_of_nonneg_left hy1 ha) (Int.le_max_right _ _)
    · have ha' : 0 ≤ -a0 := by omega
      have := Int.mul_le_mul_of_nonneg_left hy0 ha'
      simp only [Int.neg_mul] at this
      exact Int.le_trans (by omega) (Int.le_max_left _ _)
  have ha1 : a1 * y ≤ max (a1 * b0) (a1 * b1) := by
    by_cases ha : 0 ≤ a1
    · exact Int.le_trans (Int.mul_le_mul_of_nonneg_left hy1 ha) (Int.le_max_right _ _)
    · have ha' : 0 ≤ -a1 := by omega
      have := Int.mul_le_mul_of_nonneg_left hy0 ha'
      simp only [Int.neg_mul] at this
      exact Int.le_trans (by omega) (Int.le_max_left _ _)
  unfold max4
  cases m1 with
  | inl h => exact Int.le_trans h (Int.le_trans ha0 (Int.le_max_left _ _))
  | inr h => exact Int.le_trans h (Int.le_trans ha1 (Int.le_max_right _ _))

/-- Soundness of directed-rounding fixed-point multiplication:
    `mulScaled(S, a, b).lo * S ≤ x * y ≤ mulScaled(S, a, b).hi * S`. -/
theorem iv_mul_scaled_sound {S : Int} {a b : IV} {x y : Int}
    (hS : 0 < S) (hx : IV.mem x a) (hy : IV.mem y b) :
    (IV.mulScaled S a b).lo * S ≤ x * y ∧ x * y ≤ (IV.mulScaled S a b).hi * S := by
  simp only [IV.mulScaled]
  have hlo := mul_mem_corners_lo hx.1 hx.2 hy.1 hy.2
  have hhi := mul_mem_corners_hi hx.1 hx.2 hy.1 hy.2
  exact ⟨Int.le_trans (floorDiv_mul_le hS) hlo, Int.le_trans hhi (le_ceilDiv_mul hS)⟩

/-- Soundness of directed-rounding fixed-point reciprocal on positive intervals (`0 < a.lo ≤ x ≤ a.hi`). -/
theorem iv_inv_pos_sound {S : Int} {a : IV} {x : Int}
    (hS : 0 < S) (hpos : 0 < a.lo) (hx : IV.mem x a) :
    (IV.invScaled S a).lo * x ≤ S * S ∧ S * S ≤ (IV.invScaled S a).hi * x := by
  simp only [IV.invScaled]
  have hx_pos : 0 < x := Int.lt_of_lt_of_le hpos hx.1
  have ha1_pos : 0 < a.hi := Int.lt_of_lt_of_le hx_pos hx.2
  have h_lo_nonneg : 0 ≤ floorDiv (S * S) a.hi := by
    unfold floorDiv
    have hss : 0 ≤ S * S := Int.mul_nonneg (Int.le_of_lt hS) (Int.le_of_lt hS)
    exact Int.ediv_nonneg hss (Int.le_of_lt ha1_pos)
  have h_hi_nonneg : 0 ≤ ceilDiv (S * S) a.lo := by
    have h1 := floorDiv_le_ceilDiv hpos (Int.le_refl (S * S))
    have h2 : 0 ≤ floorDiv (S * S) a.lo := by
      unfold floorDiv
      exact Int.ediv_nonneg (Int.mul_nonneg (Int.le_of_lt hS) (Int.le_of_lt hS)) (Int.le_of_lt hpos)
    exact Int.le_trans h2 h1
  have hleft : floorDiv (S * S) a.hi * x ≤ S * S :=
    Int.le_trans (Int.mul_le_mul_of_nonneg_left hx.2 h_lo_nonneg) (floorDiv_mul_le ha1_pos)
  have hright : S * S ≤ ceilDiv (S * S) a.lo * x :=
    Int.le_trans (le_ceilDiv_mul hpos) (Int.mul_le_mul_of_nonneg_left hx.1 h_hi_nonneg)
  exact ⟨hleft, hright⟩

/-! ## 2. Order-3 Iterated-Integral Lohner Variational Matrix Unfolding (`compiler.py`) -/

/-- Exact 2×2 integer matrix for concrete, axiom-free algebraic proofs of the order-3 Lohner identity. -/
structure Mat2 where
  a00 : Int
  a01 : Int
  a10 : Int
  a11 : Int
  deriving DecidableEq, Repr

def Mat2.eye : Mat2 := ⟨1, 0, 0, 1⟩

def Mat2.add (x y : Mat2) : Mat2 :=
  ⟨x.a00 + y.a00, x.a01 + y.a01, x.a10 + y.a10, x.a11 + y.a11⟩

def Mat2.mul (x y : Mat2) : Mat2 :=
  ⟨x.a00 * y.a00 + x.a01 * y.a10, x.a00 * y.a01 + x.a01 * y.a11,
   x.a10 * y.a00 + x.a11 * y.a10, x.a10 * y.a01 + x.a11 * y.a11⟩

theorem mat2_mul_eye (x : Mat2) : Mat2.mul x Mat2.eye = x := by
  cases x
  simp only [Mat2.mul, Mat2.eye, Mat2.mk.injEq]
  omega

theorem mat2_add_assoc (x y z : Mat2) : Mat2.add (Mat2.add x y) z = Mat2.add x (Mat2.add y z) := by
  cases x; cases y; cases z
  simp only [Mat2.add, Mat2.mk.injEq]
  omega

theorem mat2_mul_add (a x y : Mat2) :
    Mat2.mul a (Mat2.add x y) = Mat2.add (Mat2.mul a x) (Mat2.mul a y) := by
  cases a; cases x; cases y
  simp only [Mat2.mul, Mat2.add, Mat2.mk.injEq]
  constructor
  · rw [Int.mul_add, Int.mul_add]; omega
  constructor
  · rw [Int.mul_add, Int.mul_add]; omega
  constructor
  · rw [Int.mul_add, Int.mul_add]; omega
  · rw [Int.mul_add, Int.mul_add]; omega

theorem mat2_mul_assoc (a b c : Mat2) :
    Mat2.mul (Mat2.mul a b) c = Mat2.mul a (Mat2.mul b c) := by
  cases a; cases b; cases c
  simp only [Mat2.mul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc] <;> omega

/-- Exact order-3 Lohner Picard unfolding: if `M = I + A * M`, then
    `M = I + A + A^2 + A^3 * M`. -/
theorem lohner_order3_unfold (A M : Mat2) (h : M = Mat2.add Mat2.eye (Mat2.mul A M)) :
    M = Mat2.add Mat2.eye
          (Mat2.add A
            (Mat2.add (Mat2.mul A A)
              (Mat2.mul (Mat2.mul (Mat2.mul A A) A) M))) := by
  have h1 : Mat2.mul A M = Mat2.add A (Mat2.mul (Mat2.mul A A) M) := by
    calc Mat2.mul A M
        = Mat2.mul A (Mat2.add Mat2.eye (Mat2.mul A M)) := by rw [← h]
      _ = Mat2.add (Mat2.mul A Mat2.eye) (Mat2.mul A (Mat2.mul A M)) := mat2_mul_add _ _ _
      _ = Mat2.add A (Mat2.mul (Mat2.mul A A) M) := by rw [mat2_mul_eye, ← mat2_mul_assoc]
  have h2 : Mat2.mul (Mat2.mul A A) M =
      Mat2.add (Mat2.mul A A) (Mat2.mul (Mat2.mul (Mat2.mul A A) A) M) := by
    calc Mat2.mul (Mat2.mul A A) M
        = Mat2.mul (Mat2.mul A A) (Mat2.add Mat2.eye (Mat2.mul A M)) := by rw [← h]
      _ = Mat2.add (Mat2.mul (Mat2.mul A A) Mat2.eye) (Mat2.mul (Mat2.mul A A) (Mat2.mul A M)) :=
          mat2_mul_add _ _ _
      _ = Mat2.add (Mat2.mul A A) (Mat2.mul (Mat2.mul (Mat2.mul A A) A) M) := by
          rw [mat2_mul_eye, ← mat2_mul_assoc]
  calc M = Mat2.add Mat2.eye (Mat2.mul A M) := h
    _ = Mat2.add Mat2.eye (Mat2.add A (Mat2.mul (Mat2.mul A A) M)) := by rw [h1]
    _ = Mat2.add Mat2.eye (Mat2.add A (Mat2.add (Mat2.mul A A) (Mat2.mul (Mat2.mul (Mat2.mul A A) A) M))) := by
        rw [h2]

/-- Scalar order-3 Picard unfolding: if `m = 1 + a * m`, then `m = 1 + a + a^2 + a^3 * m`. -/
theorem scalar_order3_unfold (a m : Int) (h : m = 1 + a * m) :
    m = 1 + a + a * a + a * a * a * m := by
  have h1 : a * m = a + a * a * m := by
    calc a * m = a * (1 + a * m) := by rw [← h]
      _ = a * 1 + a * (a * m) := Int.mul_add _ _ _
      _ = a + a * a * m := by rw [Int.mul_one, Int.mul_assoc]
  have h2 : a * a * m = a * a + a * a * a * m := by
    calc a * a * m = (a * a) * (1 + a * m) := by rw [← h]
      _ = (a * a) * 1 + (a * a) * (a * m) := Int.mul_add _ _ _
      _ = a * a + a * a * a * m := by rw [Int.mul_one, ← Int.mul_assoc]
  omega

/-! ## 3. Exact Minimax Alpha-Beta Pruning Optimality (`optimal_resolution.py`) -/

/-- Admissible lower-bound pruning never discards a strictly better candidate. -/
theorem minimax_lb_prune_preserves_opt {best lb cost : Nat}
    (h_admissible : lb ≤ cost) (h_prune : best ≤ lb) :
    min best cost = best := by
  omega

/-- Alpha-beta child cutoff: if a worst-case branch already reaches `≥ best`,
    the action's minimax cost `max child rest` cannot improve on `best`. -/
theorem alphabeta_child_cutoff_sound {best child rest : Nat}
    (h_cut : best ≤ child) :
    min best (max child rest) = best := by
  omega

/-- Exact unpruned minimum over a list of candidate actions `(cost, lb)`. -/
def minUnpruned (acc : Nat) : List (Nat × Nat) → Nat
  | [] => acc
  | (cost, _) :: tl => minUnpruned (min acc cost) tl

/-- Pruned branch-and-bound minimum skipping every action with `acc ≤ lb`. -/
def minPruned (acc : Nat) : List (Nat × Nat) → Nat
  | [] => acc
  | (cost, lb) :: tl =>
    if acc ≤ lb then minPruned acc tl else minPruned (min acc cost) tl

/-- Admissibility predicate: every candidate's lower bound satisfies `lb ≤ cost`. -/
def allAdmissible : List (Nat × Nat) → Prop
  | [] => True
  | (cost, lb) :: tl => lb ≤ cost ∧ allAdmissible tl

/-- Exact optimality preservation of branch-and-bound pruning across arbitrary action lists. -/
theorem exact_minimax_pruning_sound (actions : List (Nat × Nat)) (acc : Nat)
    (h : allAdmissible actions) :
    minPruned acc actions = minUnpruned acc actions := by
  induction actions generalizing acc with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨cost, lb⟩
    rcases h with ⟨h_adm, h_tl⟩
    simp only [minPruned, minUnpruned]
    split
    · next h_ge =>
      have h_eq : min acc cost = acc := minimax_lb_prune_preserves_opt h_adm h_ge
      rw [h_eq]
      exact ih acc h_tl
    · exact ih (min acc cost) h_tl

/-! ## 4. Fresh-Ancilla Firewall & Multi-Rival Bonferroni Soundness (`discovery_loop/referee.py`) -/

/-- Fresh-ancilla firewall check: returns `false` (REFUSED) iff any fresh query
    appeared in `seen` or is duplicated within `fresh`. -/
def ancillaFirewall (seen fresh : List Nat) : Bool :=
  match fresh with
  | [] => true
  | q :: rest =>
    if seen.contains q || rest.contains q then false else ancillaFirewall seen rest

theorem ancilla_seen_refused (seen : List Nat) (q : Nat) (rest : List Nat)
    (h : seen.contains q = true) :
    ancillaFirewall seen (q :: rest) = false := by
  unfold ancillaFirewall
  rw [h]
  rfl

theorem ancilla_duplicate_refused (seen : List Nat) (q : Nat) (rest : List Nat)
    (h : rest.contains q = true) :
    ancillaFirewall seen (q :: rest) = false := by
  unfold ancillaFirewall
  rw [h, Bool.or_true]
  rfl

theorem ancilla_firewall_implies_disjoint_head {seen : List Nat} {q : Nat} {rest : List Nat}
    (h : ancillaFirewall seen (q :: rest) = true) :
    seen.contains q = false ∧ rest.contains q = false ∧ ancillaFirewall seen rest = true := by
  simp only [ancillaFirewall] at h
  cases hs : seen.contains q <;> cases hr : rest.contains q <;> simp_all

/-- Exact finite-list sum over `Nat`. -/
def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

/-- Multi-rival Bonferroni FWER bound: if each of `R` rivals has scaled rejection
    numerator `≤ a`, their union-bound sum is `≤ R * a`. -/
theorem multi_rival_bonferroni_bound (errs : List Nat) (a : Nat)
    (h : ∀ e ∈ errs, e ≤ a) :
    sumNat errs ≤ errs.length * a := by
  induction errs with
  | nil => simp [sumNat]
  | cons hd tl ih =>
    simp only [sumNat, List.length_cons]
    have hhd : hd ≤ a := h hd (List.mem_cons_self ..)
    have htl : sumNat tl ≤ tl.length * a := ih (fun e he => h e (List.mem_cons_of_mem _ he))
    have hmul : (tl.length + 1) * a = tl.length * a + a := Nat.succ_mul tl.length a
    omega

/-! ## 5. Exact Modular Linear Algebra & Certificate Verification (`exact_nt/modular_linalg.py`) -/

/-- One-prime rank certificate: if `det(minor) % p ≠ 0`, then `det(minor) ≠ 0` over `Z`. -/
theorem mod_nonzero_implies_int_nonzero (d p : Int) (h : d % p ≠ 0) : d ≠ 0 := by
  intro hd
  subst hd
  exact h (Int.zero_emod p)

/-- Exact CRT uniqueness modulo coprime product `m1 * m2`:
    if `m1 ∣ d`, `m2 ∣ d`, and `Int.gcd m1 m2 = 1`, then `m1 * m2 ∣ d`. -/
theorem crt_coprime_dvd_mul {m1 m2 d : Nat}
    (hcop : Nat.Coprime m1 m2) (h1 : m1 ∣ d) (h2 : m2 ∣ d) :
    m1 * m2 ∣ d :=
  Nat.Coprime.mul_dvd_of_dvd_of_dvd hcop h1 h2

/-- Exact residual verifier soundness: any candidate `x` passing exact row residual check
    `rowDot row x = rhs` satisfies the exact linear equation unconditionally, regardless
    of how the modular/CRT proposer computed `x`. -/
def rowDot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, x :: xs => a * x + rowDot as xs

def verifyRow (row x : List Int) (rhs : Int) : Bool :=
  decide (rowDot row x = rhs)

theorem exact_residual_verifier_sound {row x : List Int} {rhs : Int}
    (h : verifyRow row x rhs = true) :
    rowDot row x = rhs := by
  simpa [verifyRow] using h

end IntervalOdeReferee
end ApedpChecked
