/-!
# Operational Discovery & Certification Soundness Core

Pure Core Lean 4.24.0 formalization under `lean_checked/ApedpChecked/`:
- Completely self-contained (NO Mathlib, NO import of any other `ApedpChecked` module).
- ZERO custom axioms, ZERO `sorry`, ZERO `native_decide`, ZERO `unsafe`, ZERO `opaque`.
- Machine-checked exact proofs of:
  1. Unified Rational-Farkas & `F_2` Hidden-Variable Exclusion:
     - `op_f2_dual_witness_unsat`
     - `op_farkas_hv_lower_bound`
     - `op_f2_hv_violation_ge_one`
  2. Post-Commitment Anytime-Valid Noisy Contextuality Soundness under arbitrary
     adaptive, memory-bearing, noncontextual / non-disturbing classical
     hidden-variable adversaries:
     - `op_contextuality_bet_step_supermartingale`
     - `op_contextuality_ville_soundness`
  3. Passive-vs-Active Separation & Committed Sequential Open-Loop Null Bound:
     - `op_passive_blindness_lower_bound`
     - `op_committed_open_loop_null_bound`
-/

namespace ApedpChecked.OpDisc

/-!
## Part 0: Self-Contained Exact Nonnegative Rationals (`OpNNQ`)
-/

structure OpNNQ where
  num : Nat
  den : Nat
  den_pos : 0 < den

namespace OpNNQ

def zero : OpNNQ := ⟨0, 1, Nat.zero_lt_one⟩
def one : OpNNQ := ⟨1, 1, Nat.zero_lt_one⟩
def ofNat (n : Nat) : OpNNQ := ⟨n, 1, Nat.zero_lt_one⟩
def invNat (n : Nat) (hn : 0 < n) : OpNNQ := ⟨1, n, hn⟩

def add (a b : OpNNQ) : OpNNQ :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : OpNNQ) : OpNNQ :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def sub (a b : OpNNQ) : OpNNQ :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def pow (a : OpNNQ) : Nat → OpNNQ
  | 0 => one
  | n + 1 => mul a (pow a n)

def le (a b : OpNNQ) : Prop := a.num * b.den ≤ b.num * a.den
def eqv (a b : OpNNQ) : Prop := a.num * b.den = b.num * a.den

instance : LE OpNNQ := ⟨OpNNQ.le⟩

instance : DecidableRel (fun a b : OpNNQ => a ≤ b) :=
  fun a b => inferInstanceAs (Decidable (a.num * b.den ≤ b.num * a.den))

end OpNNQ

theorem op_nnq_le_refl (a : OpNNQ) : a ≤ a :=
  Nat.le_refl _

theorem op_nnq_eqv_le {a b : OpNNQ} (h : OpNNQ.eqv a b) : a ≤ b :=
  Nat.le_of_eq h

theorem op_nnq_eqv_symm {a b : OpNNQ} (h : OpNNQ.eqv a b) : OpNNQ.eqv b a :=
  Eq.symm h

theorem op_nnq_le_trans {a b c : OpNNQ} (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c := by
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    Nat.mul_le_mul_right c.den hab
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    Nat.mul_le_mul_right a.den hbc
  have hmid : b.num * a.den * c.den = b.num * c.den * a.den := by
    rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, ← Nat.mul_assoc]
  have h12 : a.num * b.den * c.den ≤ c.num * b.den * a.den :=
    Nat.le_trans h1 (hmid ▸ h2)
  have hl : a.num * b.den * c.den = (a.num * c.den) * b.den := by
    rw [Nat.mul_assoc, Nat.mul_comm b.den c.den, ← Nat.mul_assoc]
  have hr : c.num * b.den * a.den = (c.num * a.den) * b.den := by
    rw [Nat.mul_assoc, Nat.mul_comm b.den a.den, ← Nat.mul_assoc]
  rw [hl, hr] at h12
  exact Nat.le_of_mul_le_mul_right h12 b.den_pos

theorem op_nnq_eqv_trans {a b c : OpNNQ} (hab : OpNNQ.eqv a b) (hbc : OpNNQ.eqv b c) :
    OpNNQ.eqv a c :=
  Nat.le_antisymm
    (op_nnq_le_trans (op_nnq_eqv_le hab) (op_nnq_eqv_le hbc))
    (op_nnq_le_trans (op_nnq_eqv_le (op_nnq_eqv_symm hbc)) (op_nnq_eqv_le (op_nnq_eqv_symm hab)))

theorem op_nnq_zero_le (a : OpNNQ) : OpNNQ.zero ≤ a := by
  change 0 * a.den ≤ a.num * 1
  rw [Nat.zero_mul]
  exact Nat.zero_le _

theorem op_nnq_zero_add_eqv (a : OpNNQ) : OpNNQ.eqv (OpNNQ.add OpNNQ.zero a) a := by
  change (0 * a.den + a.num * 1) * a.den = a.num * (1 * a.den)
  rw [Nat.zero_mul, Nat.zero_add, Nat.mul_one, Nat.one_mul]

theorem op_nnq_add_zero_eqv (a : OpNNQ) : OpNNQ.eqv (OpNNQ.add a OpNNQ.zero) a := by
  change (a.num * 1 + 0 * a.den) * a.den = a.num * (a.den * 1)
  rw [Nat.zero_mul, Nat.add_zero, Nat.mul_one, Nat.mul_one]

theorem op_nnq_add_comm_eqv (a b : OpNNQ) :
    OpNNQ.eqv (OpNNQ.add a b) (OpNNQ.add b a) := by
  change (a.num * b.den + b.num * a.den) * (b.den * a.den) =
      (b.num * a.den + a.num * b.den) * (a.den * b.den)
  rw [Nat.add_comm (a.num * b.den) (b.num * a.den), Nat.mul_comm b.den a.den]

theorem op_nnq_add_assoc_eqv (a b c : OpNNQ) :
    OpNNQ.eqv (OpNNQ.add (OpNNQ.add a b) c) (OpNNQ.add a (OpNNQ.add b c)) := by
  change ((a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den)) *
      (a.den * (b.den * c.den)) =
      (a.num * (b.den * c.den) + (b.num * c.den + c.num * b.den) * a.den) *
      ((a.den * b.den) * c.den)
  rw [Nat.add_mul, Nat.add_mul]
  have h1 : a.num * b.den * c.den = a.num * (b.den * c.den) := Nat.mul_assoc _ _ _
  have h2 : b.num * a.den * c.den = b.num * c.den * a.den := by
    rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, ← Nat.mul_assoc]
  have h3 : c.num * (a.den * b.den) = c.num * b.den * a.den := by
    rw [Nat.mul_comm a.den b.den, ← Nat.mul_assoc]
  rw [h1, h2, h3, Nat.mul_assoc a.den b.den c.den,
      Nat.add_mul (b.num * c.den) (c.num * b.den) a.den,
      Nat.add_mul (a.num * (b.den * c.den)) (b.num * c.den * a.den + c.num * b.den * a.den),
      Nat.add_mul (b.num * c.den * a.den) (c.num * b.den * a.den),
      Nat.add_mul (a.num * (b.den * c.den)) (b.num * c.den * a.den),
      Nat.add_assoc]

theorem op_nnq_add_le_add {a b c d : OpNNQ} (hab : a ≤ b) (hcd : c ≤ d) :
    OpNNQ.add a c ≤ OpNNQ.add b d := by
  change (a.num * c.den + c.num * a.den) * (b.den * d.den) ≤
      (b.num * d.den + d.num * b.den) * (a.den * c.den)
  rw [Nat.add_mul, Nat.add_mul]
  have h1 : (a.num * c.den) * (b.den * d.den) ≤ (b.num * d.den) * (a.den * c.den) := by
    have p1 : (a.num * c.den) * (b.den * d.den) = (c.den * d.den) * (a.num * b.den) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm c.den b.den d.den, ← Nat.mul_assoc a.num b.den,
          Nat.mul_comm (a.num * b.den) (c.den * d.den)]
    have p2 : (b.num * d.den) * (a.den * c.den) = (c.den * d.den) * (b.num * a.den) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm d.den a.den c.den, ← Nat.mul_assoc b.num a.den,
          Nat.mul_comm d.den c.den, Nat.mul_comm (b.num * a.den) (c.den * d.den)]
    rw [p1, p2]
    exact Nat.mul_le_mul_left (c.den * d.den) hab
  have h2 : (c.num * a.den) * (b.den * d.den) ≤ (d.num * b.den) * (a.den * c.den) := by
    have p3 : (c.num * a.den) * (b.den * d.den) = (a.den * b.den) * (c.num * d.den) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm a.den b.den d.den,
          Nat.mul_left_comm c.num b.den (a.den * d.den),
          Nat.mul_left_comm c.num a.den d.den, ← Nat.mul_assoc b.den a.den,
          Nat.mul_comm b.den a.den]
    have p4 : (d.num * b.den) * (a.den * c.den) = (a.den * b.den) * (d.num * c.den) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm b.den a.den c.den,
          Nat.mul_left_comm d.num a.den (b.den * c.den),
          Nat.mul_left_comm d.num b.den c.den, ← Nat.mul_assoc a.den b.den]
    rw [p3, p4]
    exact Nat.mul_le_mul_left (a.den * b.den) hcd
  exact Nat.add_le_add h1 h2

theorem op_nnq_add_eqv_add {a b c d : OpNNQ} (hab : OpNNQ.eqv a b) (hcd : OpNNQ.eqv c d) :
    OpNNQ.eqv (OpNNQ.add a c) (OpNNQ.add b d) :=
  Nat.le_antisymm
    (op_nnq_add_le_add (op_nnq_eqv_le hab) (op_nnq_eqv_le hcd))
    (op_nnq_add_le_add (op_nnq_eqv_le (op_nnq_eqv_symm hab))
      (op_nnq_eqv_le (op_nnq_eqv_symm hcd)))

theorem op_nnq_add4_swap_eqv (a b c d : OpNNQ) :
    OpNNQ.eqv (OpNNQ.add (OpNNQ.add a b) (OpNNQ.add c d))
      (OpNNQ.add (OpNNQ.add a c) (OpNNQ.add b d)) := by
  have h1 := op_nnq_add_assoc_eqv a b (OpNNQ.add c d)
  have hmid : OpNNQ.eqv (OpNNQ.add b (OpNNQ.add c d)) (OpNNQ.add c (OpNNQ.add b d)) :=
    op_nnq_eqv_trans (op_nnq_eqv_symm (op_nnq_add_assoc_eqv b c d))
      (op_nnq_eqv_trans (op_nnq_add_eqv_add (op_nnq_add_comm_eqv b c) rfl)
        (op_nnq_add_assoc_eqv c b d))
  have h2 := op_nnq_add_eqv_add (a := a) (b := a) rfl hmid
  have h3 := op_nnq_eqv_symm (op_nnq_add_assoc_eqv a c (OpNNQ.add b d))
  exact op_nnq_eqv_trans h1 (op_nnq_eqv_trans h2 h3)

theorem op_nnq_le_add_left (a b : OpNNQ) : b ≤ OpNNQ.add a b :=
  op_nnq_le_trans (op_nnq_eqv_le (op_nnq_eqv_symm (op_nnq_zero_add_eqv b)))
    (op_nnq_add_le_add (op_nnq_zero_le a) (op_nnq_le_refl b))

theorem op_nnq_le_add_right (a b : OpNNQ) : a ≤ OpNNQ.add a b :=
  op_nnq_le_trans (op_nnq_eqv_le (op_nnq_eqv_symm (op_nnq_add_zero_eqv a)))
    (op_nnq_add_le_add (op_nnq_le_refl a) (op_nnq_zero_le b))

theorem op_nnq_mul_zero_eqv (a : OpNNQ) : OpNNQ.eqv (OpNNQ.mul a OpNNQ.zero) OpNNQ.zero := by
  change (a.num * 0) * 1 = 0 * (a.den * 1)
  rw [Nat.mul_zero, Nat.zero_mul, Nat.zero_mul]

theorem op_nnq_zero_mul_eqv (a : OpNNQ) : OpNNQ.eqv (OpNNQ.mul OpNNQ.zero a) OpNNQ.zero := by
  change (0 * a.num) * 1 = 0 * (1 * a.den)
  rw [Nat.zero_mul, Nat.zero_mul, Nat.zero_mul]

theorem op_nnq_one_mul_eqv (a : OpNNQ) : OpNNQ.eqv (OpNNQ.mul OpNNQ.one a) a := by
  change (1 * a.num) * a.den = a.num * (1 * a.den)
  rw [Nat.one_mul, Nat.one_mul]

theorem op_nnq_mul_one_eqv (a : OpNNQ) : OpNNQ.eqv (OpNNQ.mul a OpNNQ.one) a := by
  change (a.num * 1) * a.den = a.num * (a.den * 1)
  rw [Nat.mul_one, Nat.mul_one]

theorem op_nnq_mul_comm_eqv (a b : OpNNQ) :
    OpNNQ.eqv (OpNNQ.mul a b) (OpNNQ.mul b a) := by
  change (a.num * b.num) * (b.den * a.den) = (b.num * a.num) * (a.den * b.den)
  rw [Nat.mul_comm a.num b.num, Nat.mul_comm b.den a.den]

theorem op_nnq_mul_assoc_eqv (a b c : OpNNQ) :
    OpNNQ.eqv (OpNNQ.mul (OpNNQ.mul a b) c) (OpNNQ.mul a (OpNNQ.mul b c)) := by
  change ((a.num * b.num) * c.num) * (a.den * (b.den * c.den)) =
      (a.num * (b.num * c.num)) * ((a.den * b.den) * c.den)
  rw [Nat.mul_assoc a.num b.num c.num, Nat.mul_assoc a.den b.den c.den]

theorem op_nnq_mul_le_left (c : OpNNQ) {a b : OpNNQ} (hab : a ≤ b) :
    OpNNQ.mul c a ≤ OpNNQ.mul c b := by
  change (c.num * a.num) * (c.den * b.den) ≤ (c.num * b.num) * (c.den * a.den)
  have hl : (c.num * a.num) * (c.den * b.den) = (c.num * c.den) * (a.num * b.den) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm a.num c.den b.den, ← Nat.mul_assoc c.num c.den]
  have hr : (c.num * b.num) * (c.den * a.den) = (c.num * c.den) * (b.num * a.den) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm b.num c.den a.den, ← Nat.mul_assoc c.num c.den]
  rw [hl, hr]
  exact Nat.mul_le_mul_left (c.num * c.den) hab

theorem op_nnq_mul_le_right (c : OpNNQ) {a b : OpNNQ} (hab : a ≤ b) :
    OpNNQ.mul a c ≤ OpNNQ.mul b c :=
  op_nnq_le_trans (op_nnq_eqv_le (op_nnq_mul_comm_eqv a c))
    (op_nnq_le_trans (op_nnq_mul_le_left c hab) (op_nnq_eqv_le (op_nnq_mul_comm_eqv c b)))

theorem op_nnq_mul_eqv_left (c : OpNNQ) {a b : OpNNQ} (hab : OpNNQ.eqv a b) :
    OpNNQ.eqv (OpNNQ.mul c a) (OpNNQ.mul c b) :=
  Nat.le_antisymm
    (op_nnq_mul_le_left c (op_nnq_eqv_le hab))
    (op_nnq_mul_le_left c (op_nnq_eqv_le (op_nnq_eqv_symm hab)))

theorem op_nnq_mul_eqv_right (c : OpNNQ) {a b : OpNNQ} (hab : OpNNQ.eqv a b) :
    OpNNQ.eqv (OpNNQ.mul a c) (OpNNQ.mul b c) :=
  Nat.le_antisymm
    (op_nnq_mul_le_right c (op_nnq_eqv_le hab))
    (op_nnq_mul_le_right c (op_nnq_eqv_le (op_nnq_eqv_symm hab)))

theorem op_nnq_mul_add_eqv (c a b : OpNNQ) :
    OpNNQ.eqv (OpNNQ.mul c (OpNNQ.add a b)) (OpNNQ.add (OpNNQ.mul c a) (OpNNQ.mul c b)) := by
  change (c.num * (a.num * b.den + b.num * a.den)) * ((c.den * a.den) * (c.den * b.den)) =
      ((c.num * a.num) * (c.den * b.den) + (c.num * b.num) * (c.den * a.den)) *
      (c.den * (a.den * b.den))
  rw [Nat.mul_add, Nat.add_mul, Nat.add_mul]
  have h1 : c.num * (a.num * b.den) * ((c.den * a.den) * (c.den * b.den)) =
      (c.num * a.num) * (c.den * b.den) * (c.den * (a.den * b.den)) := by
    rw [← Nat.mul_assoc c.num a.num b.den, Nat.mul_assoc (c.num * a.num) b.den,
        Nat.mul_comm (c.den * a.den) (c.den * b.den),
        Nat.mul_left_comm b.den (c.den * b.den) (c.den * a.den),
        ← Nat.mul_assoc (c.num * a.num) (c.den * b.den),
        Nat.mul_left_comm b.den c.den a.den, Nat.mul_comm b.den a.den]
  have h2 : c.num * (b.num * a.den) * ((c.den * a.den) * (c.den * b.den)) =
      (c.num * b.num) * (c.den * a.den) * (c.den * (a.den * b.den)) := by
    rw [← Nat.mul_assoc c.num b.num a.den, Nat.mul_assoc (c.num * b.num) a.den,
        Nat.mul_left_comm a.den (c.den * a.den) (c.den * b.den),
        ← Nat.mul_assoc (c.num * b.num) (c.den * a.den),
        Nat.mul_left_comm a.den c.den b.den]
  rw [h1, h2]

theorem op_nnq_add_mul_eqv (a b c : OpNNQ) :
    OpNNQ.eqv (OpNNQ.mul (OpNNQ.add a b) c) (OpNNQ.add (OpNNQ.mul a c) (OpNNQ.mul b c)) :=
  op_nnq_eqv_trans (op_nnq_mul_comm_eqv (OpNNQ.add a b) c)
    (op_nnq_eqv_trans (op_nnq_mul_add_eqv c a b)
      (op_nnq_add_eqv_add (op_nnq_mul_comm_eqv c a) (op_nnq_mul_comm_eqv c b)))

theorem op_nnq_add_sub_one_eqv {p : OpNNQ} (hp : p ≤ OpNNQ.one) :
    OpNNQ.eqv (OpNNQ.add p (OpNNQ.sub OpNNQ.one p)) OpNNQ.one := by
  have hle : p.num ≤ p.den := by
    change p.num * 1 ≤ 1 * p.den at hp
    rw [Nat.mul_one, Nat.one_mul] at hp
    exact hp
  change (p.num * (1 * p.den) + (1 * p.den - p.num * 1) * p.den) * 1 =
      1 * (p.den * (1 * p.den))
  rw [Nat.mul_one, Nat.one_mul, Nat.mul_one, Nat.one_mul, ← Nat.add_mul,
      Nat.add_sub_of_le hle]

/-!
## Part I: Unified Rational-Farkas & `F_2` Hidden-Variable Exclusion
-/

/-- Evaluate the `F_2` inner product of a row `r` with a global binary assignment
    `x : Nat → Bool`, starting at column offset `col`. -/
def dotF2At (r : List Bool) (x : Nat → Bool) (col : Nat) : Bool :=
  match r with
  | [] => false
  | a :: rest => xor (a && x col) (dotF2At rest x (col + 1))

def dotF2 (r : List Bool) (x : Nat → Bool) : Bool :=
  dotF2At r x 0

def xorVec : List Bool → List Bool → List Bool
  | [], ys => ys
  | xs, [] => xs
  | a :: as, b :: bs => xor a b :: xorVec as bs

def allFalse : List Bool → Bool
  | [] => true
  | a :: rest => (!a) && allFalse rest

/-- Compute the `F_2` linear combination `y^T A` of rows of `A`. -/
def combineRows : List (List Bool) → List Bool → List Bool
  | [], _ => []
  | _, [] => []
  | r :: rs, yi :: ys =>
      if yi then xorVec r (combineRows rs ys) else combineRows rs ys

/-- Compute the `F_2` inner product `y^T b`. -/
def dotBool : List Bool → List Bool → Bool
  | [], _ => false
  | _, [] => false
  | a :: as, b :: bs => xor (a && b) (dotBool as bs)

/-- Computable `F_2` dual witness verifier (`y^T A = 0` and `y^T b = 1` mod 2). -/
def checkF2Dual (A : List (List Bool)) (b y : List Bool) : Bool :=
  (A.length == b.length) &&
  (y.length == A.length) &&
  allFalse (combineRows A y) &&
  dotBool y b

/-- Indicator that context equation `j` (`A_j · x = b_j` mod 2) is violated by
    global noncontextual binary assignment `x : Nat → Bool`. -/
def rowViolated (A : List (List Bool)) (b : List Bool) (x : Nat → Bool) (j : Nat) : Bool :=
  match A[j]?, b[j]? with
  | some r, some bj => xor (dotF2 r x) bj
  | _, _ => false

/-- Support indices `{ j | y_j = true }` in strictly increasing order. -/
def dualSupportFrom (y : List Bool) (idx : Nat) : List Nat :=
  match y with
  | [] => []
  | yi :: ys =>
      if yi then idx :: dualSupportFrom ys (idx + 1)
      else dualSupportFrom ys (idx + 1)

def dualSupport (y : List Bool) : List Nat :=
  dualSupportFrom y 0

def xorViolations : List (List Bool) → List Bool → List Bool → (Nat → Bool) → Bool
  | r :: rs, bj :: bs, yi :: ys, x =>
      let rest := xorViolations rs bs ys x
      if yi then xor (xor (dotF2 r x) bj) rest else rest
  | _, _, _, _ => false

theorem op_dotF2At_xorVec (u v : List Bool) (x : Nat → Bool) (col : Nat) :
    dotF2At (xorVec u v) x col = xor (dotF2At u x col) (dotF2At v x col) := by
  induction u generalizing v col with
  | nil =>
    cases v with
    | nil => rfl
    | cons b bs =>
      change dotF2At (b :: bs) x col = xor false (dotF2At (b :: bs) x col)
      cases dotF2At (b :: bs) x col <;> rfl
  | cons a as ih =>
    cases v with
    | nil =>
      change dotF2At (a :: as) x col = xor (dotF2At (a :: as) x col) false
      cases dotF2At (a :: as) x col <;> rfl
    | cons b bs =>
      change xor ((xor a b) && x col) (dotF2At (xorVec as bs) x (col + 1)) =
        xor (xor (a && x col) (dotF2At as x (col + 1)))
            (xor (b && x col) (dotF2At bs x (col + 1)))
      rw [ih bs (col + 1)]
      cases a <;> cases b <;> cases x col <;>
        cases dotF2At as x (col + 1) <;> cases dotF2At bs x (col + 1) <;> rfl

theorem op_dotF2At_allFalse (v : List Bool) (x : Nat → Bool) (col : Nat)
    (hv : allFalse v = true) : dotF2At v x col = false := by
  induction v generalizing col with
  | nil => rfl
  | cons a as ih =>
    cases a with
    | true => cases hv
    | false =>
      change xor (false && x col) (dotF2At as x (col + 1)) = false
      rw [ih (col + 1) hv]
      rfl

theorem op_xorViolations_eq (A : List (List Bool)) (b y : List Bool) (x : Nat → Bool)
    (hab : A.length = b.length) (hya : y.length = A.length) :
    xorViolations A b y x = xor (dotF2 (combineRows A y) x) (dotBool y b) := by
  induction A generalizing b y with
  | nil =>
    cases b with
    | nil =>
      cases y with
      | nil => rfl
      | cons _ _ => cases hya
    | cons _ _ => cases hab
  | cons r rs ih =>
    cases b with
    | nil => cases hab
    | cons bj bs =>
      cases y with
      | nil => cases hya
      | cons yi ys =>
        have hab' : rs.length = bs.length := Nat.succ.inj hab
        have hya' : ys.length = rs.length := Nat.succ.inj hya
        have hrec := ih bs ys hab' hya'
        cases yi with
        | false =>
          change xorViolations rs bs ys x =
            xor (dotF2 (combineRows rs ys) x) (xor (false && bj) (dotBool ys bs))
          rw [hrec]
          cases dotF2 (combineRows rs ys) x <;> cases dotBool ys bs <;> rfl
        | true =>
          change xor (xor (dotF2 r x) bj) (xorViolations rs bs ys x) =
            xor (dotF2 (xorVec r (combineRows rs ys)) x)
                (xor (true && bj) (dotBool ys bs))
          rw [hrec]
          change xor (xor (dotF2 r x) bj) (xor (dotF2 (combineRows rs ys) x) (dotBool ys bs)) =
            xor (dotF2At (xorVec r (combineRows rs ys)) x 0)
                (xor (true && bj) (dotBool ys bs))
          rw [op_dotF2At_xorVec r (combineRows rs ys) x 0]
          change xor (xor (dotF2 r x) bj) (xor (dotF2 (combineRows rs ys) x) (dotBool ys bs)) =
            xor (xor (dotF2 r x) (dotF2 (combineRows rs ys) x))
                (xor (true && bj) (dotBool ys bs))
          cases dotF2 r x <;> cases bj <;> cases dotF2 (combineRows rs ys) x <;>
            cases dotBool ys bs <;> rfl

theorem op_mem_dualSupportFrom (y : List Bool) (idx j : Nat) :
    j ∈ dualSupportFrom y idx ↔ ∃ k, j = idx + k ∧ y[k]? = some true := by
  induction y generalizing idx with
  | nil =>
    constructor
    · intro h; cases h
    · rintro ⟨k, _, hk⟩; cases hk
  | cons yi ys ih =>
    cases yi with
    | false =>
      change j ∈ dualSupportFrom ys (idx + 1) ↔
        ∃ k, j = idx + k ∧ (false :: ys)[k]? = some true
      rw [ih (idx + 1)]
      constructor
      · rintro ⟨k', rfl, hk'⟩
        refine ⟨k' + 1, ?_, hk'⟩
        rw [Nat.add_assoc, Nat.add_comm 1 k']
      · rintro ⟨k, rfl, hk⟩
        cases k with
        | zero => cases hk
        | succ k' =>
          refine ⟨k', ?_, hk⟩
          rw [Nat.add_assoc, Nat.add_comm 1 k']
    | true =>
      change j ∈ idx :: dualSupportFrom ys (idx + 1) ↔
        ∃ k, j = idx + k ∧ (true :: ys)[k]? = some true
      constructor
      · intro h
        cases h with
        | head => exact ⟨0, by rw [Nat.add_zero], rfl⟩
        | tail _ hmem =>
          rcases (ih (idx + 1)).mp hmem with ⟨k', rfl, hk'⟩
          refine ⟨k' + 1, ?_, hk'⟩
          rw [Nat.add_assoc, Nat.add_comm 1 k']
      · rintro ⟨k, rfl, hk⟩
        cases k with
        | zero =>
          rw [Nat.add_zero]
          exact List.Mem.head _
        | succ k' =>
          apply List.Mem.tail
          apply (ih (idx + 1)).mpr
          refine ⟨k', ?_, hk⟩
          rw [Nat.add_assoc, Nat.add_comm 1 k']

theorem op_mem_dualSupport (y : List Bool) (j : Nat) :
    j ∈ dualSupport y ↔ y[j]? = some true := by
  rw [dualSupport, op_mem_dualSupportFrom]
  constructor
  · rintro ⟨k, rfl, hk⟩
    rw [Nat.zero_add]
    exact hk
  · intro hj
    exact ⟨j, by rw [Nat.zero_add], hj⟩

theorem op_xorViolations_exists (A : List (List Bool)) (b y : List Bool) (x : Nat → Bool)
    (hxor : xorViolations A b y x = true) :
    ∃ j, y[j]? = some true ∧ rowViolated A b x j = true := by
  induction A generalizing b y with
  | nil => cases hxor
  | cons r rs ih =>
    cases b with
    | nil => cases hxor
    | cons bj bs =>
      cases y with
      | nil => cases hxor
      | cons yi ys =>
        cases yi with
        | false =>
          rcases ih bs ys hxor with ⟨j', hy', hv'⟩
          exact ⟨j' + 1, hy', hv'⟩
        | true =>
          change xor (xor (dotF2 r x) bj) (xorViolations rs bs ys x) = true at hxor
          cases hv0 : xor (dotF2 r x) bj with
          | true =>
            exact ⟨0, rfl, hv0⟩
          | false =>
            rw [hv0] at hxor
            have hrest : xorViolations rs bs ys x = true := by
              cases hr : xorViolations rs bs ys x
              · rw [hr] at hxor; cases hxor
              · rfl
            rcases ih bs ys hrest with ⟨j', hy', hv'⟩
            exact ⟨j' + 1, hy', hv'⟩

/-- Theorem 1 (`F_2` Dual Witness Unsatisfiability):
    Whenever the computable dual verifier `checkF2Dual A b y = true` succeeds
    (`y^T A = 0` and `y^T b = 1` mod 2), EVERY noncontextual global binary
    assignment `x : Nat → Bool` violates at least one context equation `j ∈ supp(y)`. -/
theorem op_f2_dual_witness_unsat
    (A : List (List Bool)) (b y : List Bool)
    (hdual : checkF2Dual A b y = true)
    (x : Nat → Bool) :
    ∃ j, j ∈ dualSupport y ∧ rowViolated A b x j = true := by
  unfold checkF2Dual at hdual
  cases h1 : (A.length == b.length) <;>
    cases h2 : (y.length == A.length) <;>
    cases h3 : allFalse (combineRows A y) <;>
    cases h4 : dotBool y b <;>
    simp only [h1, h2, h3, h4, Bool.false_and, Bool.and_false, Bool.true_and] at hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · cases hdual
  · have hab : A.length = b.length := Nat.eq_of_beq_eq_true (by simpa using h1)
    have hya : y.length = A.length := Nat.eq_of_beq_eq_true (by simpa using h2)
    have hdot : dotF2 (combineRows A y) x = false :=
      op_dotF2At_allFalse (combineRows A y) x 0 h3
    have hxor : xorViolations A b y x = true := by
      rw [op_xorViolations_eq A b y x hab hya, hdot, h4]
      rfl
    rcases op_xorViolations_exists A b y x hxor with ⟨j, hyj, hvj⟩
    exact ⟨j, (op_mem_dualSupport y j).mpr hyj, hvj⟩

/-! ### Finite Classical Noncontextual Hidden-Variable Distributions & Rational Farkas Bound -/

/-- A finite-support noncontextual / non-disturbing classical hidden-variable
    distribution over deterministic global states `α`, encoded as `(weight, state)`
    pairs with exact nonnegative rational weights. -/
abbrev HVDist (α : Type) := List (OpNNQ × α)

def hvTotalWeight {α : Type} : HVDist α → OpNNQ
  | [] => OpNNQ.zero
  | (p, _) :: rest => OpNNQ.add p (hvTotalWeight rest)

/-- `IsProbDist μ` asserts exact probability normalization (`∑ p_i = 1`). -/
def IsProbDist {α : Type} (μ : HVDist α) : Prop :=
  OpNNQ.eqv (hvTotalWeight μ) OpNNQ.one

def hvEventProb {α : Type} (μ : HVDist α) (ev : α → Bool) : OpNNQ :=
  match μ with
  | [] => OpNNQ.zero
  | (p, x) :: rest =>
      OpNNQ.add (if ev x then p else OpNNQ.zero) (hvEventProb rest ev)

def hvExpect {α : Type} (μ : HVDist α) (f : α → OpNNQ) : OpNNQ :=
  match μ with
  | [] => OpNNQ.zero
  | (p, x) :: rest => OpNNQ.add (OpNNQ.mul p (f x)) (hvExpect rest f)

/-- Deterministic weighted violation score `∑_{(w_j, j)} w_j * 1[viol x j]`. -/
def detWeightedViol {α : Type} (viol : α → Nat → Bool)
    (weights : List (OpNNQ × Nat)) (x : α) : OpNNQ :=
  match weights with
  | [] => OpNNQ.zero
  | (wj, j) :: rest =>
      OpNNQ.add (if viol x j then wj else OpNNQ.zero) (detWeightedViol viol rest x)

/-- Expected weighted violation score `∑_{(w_j, j)} w_j * P_μ[viol · j]`. -/
def hvWeightedViol {α : Type} (viol : α → Nat → Bool)
    (weights : List (OpNNQ × Nat)) (μ : HVDist α) : OpNNQ :=
  match weights with
  | [] => OpNNQ.zero
  | (wj, j) :: rest =>
      OpNNQ.add (OpNNQ.mul wj (hvEventProb μ (fun x => viol x j)))
                (hvWeightedViol viol rest μ)

/-- Sum of per-context violation probabilities `∑_{j ∈ supp} P_μ[row j violated]`. -/
def hvSupportViolSum (A : List (List Bool)) (b : List Bool)
    (supp : List Nat) (μ : HVDist (Nat → Bool)) : OpNNQ :=
  match supp with
  | [] => OpNNQ.zero
  | j :: rest =>
      OpNNQ.add (hvEventProb μ (fun x => rowViolated A b x j))
                (hvSupportViolSum A b rest μ)

/-- Sum of per-context satisfaction probabilities `∑_{j ∈ supp} P_μ[row j satisfied]`. -/
def hvSupportSatSum (A : List (List Bool)) (b : List Bool)
    (supp : List Nat) (μ : HVDist (Nat → Bool)) : OpNNQ :=
  match supp with
  | [] => OpNNQ.zero
  | j :: rest =>
      OpNNQ.add (hvEventProb μ (fun x => !(rowViolated A b x j)))
                (hvSupportSatSum A b rest μ)

theorem op_hvExpect_zero_eqv {α : Type} (μ : HVDist α) :
    OpNNQ.eqv (hvExpect μ (fun _ => OpNNQ.zero)) OpNNQ.zero := by
  induction μ with
  | nil => rfl
  | cons pair rest ih =>
    rcases pair with ⟨p, _⟩
    exact op_nnq_eqv_trans
      (op_nnq_add_eqv_add (op_nnq_mul_zero_eqv p) ih)
      (op_nnq_zero_add_eqv OpNNQ.zero)

theorem op_hvExpect_add_eqv {α : Type} (μ : HVDist α) (f g : α → OpNNQ) :
    OpNNQ.eqv (hvExpect μ (fun x => OpNNQ.add (f x) (g x)))
      (OpNNQ.add (hvExpect μ f) (hvExpect μ g)) := by
  induction μ with
  | nil =>
    exact op_nnq_eqv_symm (op_nnq_zero_add_eqv OpNNQ.zero)
  | cons pair rest ih =>
    rcases pair with ⟨p, x⟩
    exact op_nnq_eqv_trans
      (op_nnq_add_eqv_add (op_nnq_mul_add_eqv p (f x) (g x)) ih)
      (op_nnq_add4_swap_eqv (OpNNQ.mul p (f x)) (OpNNQ.mul p (g x))
        (hvExpect rest f) (hvExpect rest g))

theorem op_hvExpect_mul_left_eqv {α : Type} (μ : HVDist α) (c : OpNNQ) (f : α → OpNNQ) :
    OpNNQ.eqv (OpNNQ.mul c (hvExpect μ f)) (hvExpect μ (fun x => OpNNQ.mul c (f x))) := by
  induction μ with
  | nil => exact op_nnq_mul_zero_eqv c
  | cons pair rest ih =>
    rcases pair with ⟨p, x⟩
    have hcomm : OpNNQ.eqv (OpNNQ.mul c (OpNNQ.mul p (f x))) (OpNNQ.mul p (OpNNQ.mul c (f x))) :=
      op_nnq_eqv_trans (op_nnq_eqv_symm (op_nnq_mul_assoc_eqv c p (f x)))
        (op_nnq_eqv_trans (op_nnq_mul_eqv_right (f x) (op_nnq_mul_comm_eqv c p))
          (op_nnq_mul_assoc_eqv p c (f x)))
    exact op_nnq_eqv_trans (op_nnq_mul_add_eqv c (OpNNQ.mul p (f x)) (hvExpect rest f))
      (op_nnq_add_eqv_add hcomm ih)

theorem op_hvExpect_mono {α : Type} (μ : HVDist α) (f g : α → OpNNQ)
    (hfg : ∀ x, f x ≤ g x) : hvExpect μ f ≤ hvExpect μ g := by
  induction μ with
  | nil => exact op_nnq_le_refl _
  | cons pair rest ih =>
    rcases pair with ⟨p, x⟩
    exact op_nnq_add_le_add (op_nnq_mul_le_left p (hfg x)) ih

theorem op_hvExpect_const_le {α : Type} (μ : HVDist α) (L : OpNNQ) (f : α → OpNNQ)
    (hL : ∀ x, L ≤ f x) : OpNNQ.mul (hvTotalWeight μ) L ≤ hvExpect μ f := by
  induction μ with
  | nil => exact op_nnq_eqv_le (op_nnq_zero_mul_eqv L)
  | cons pair rest ih =>
    rcases pair with ⟨p, x⟩
    exact op_nnq_le_trans
      (op_nnq_eqv_le (op_nnq_add_mul_eqv p (hvTotalWeight rest) L))
      (op_nnq_add_le_add (op_nnq_mul_le_left p (hL x)) ih)

theorem op_hvExpect_indicator_eqv {α : Type} (μ : HVDist α) (ev : α → Bool) (w : OpNNQ) :
    OpNNQ.eqv (hvExpect μ (fun x => if ev x then w else OpNNQ.zero))
      (OpNNQ.mul w (hvEventProb μ ev)) := by
  induction μ with
  | nil => exact op_nnq_eqv_symm (op_nnq_mul_zero_eqv w)
  | cons pair rest ih =>
    rcases pair with ⟨p, x⟩
    have hhead : OpNNQ.eqv
        (OpNNQ.mul p (if ev x then w else OpNNQ.zero))
        (OpNNQ.mul w (if ev x then p else OpNNQ.zero)) := by
      cases ev x with
      | true => exact op_nnq_mul_comm_eqv p w
      | false =>
        exact op_nnq_eqv_trans (op_nnq_mul_zero_eqv p) (op_nnq_eqv_symm (op_nnq_mul_zero_eqv w))
    exact op_nnq_eqv_trans
      (op_nnq_add_eqv_add hhead ih)
      (op_nnq_eqv_symm (op_nnq_mul_add_eqv w (if ev x then p else OpNNQ.zero) (hvEventProb rest ev)))

theorem op_hvExpect_detWeightedViol_eqv {α : Type} (viol : α → Nat → Bool)
    (weights : List (OpNNQ × Nat)) (μ : HVDist α) :
    OpNNQ.eqv (hvExpect μ (detWeightedViol viol weights)) (hvWeightedViol viol weights μ) := by
  induction weights with
  | nil => exact op_hvExpect_zero_eqv μ
  | cons item rest ih =>
    rcases item with ⟨wj, j⟩
    exact op_nnq_eqv_trans
      (op_hvExpect_add_eqv μ (fun x => if viol x j then wj else OpNNQ.zero)
        (detWeightedViol viol rest))
      (op_nnq_add_eqv_add (op_hvExpect_indicator_eqv μ (fun x => viol x j) wj) ih)

/-- Theorem 2 (General Rational-Farkas Hidden-Variable Lower Bound):
    For any finite list of nonnegative rational weights `(w_j, j)` and rational
    lower bound `L`, if every deterministic global state `x` satisfies
    `L ≤ ∑_j w_j * 1[viol x j]`, then EVERY noncontextual / non-disturbing
    classical hidden-variable probability distribution `μ` (`IsProbDist μ`)
    satisfies `L ≤ ∑_j w_j * P_μ[viol · j]`. -/
theorem op_farkas_hv_lower_bound
    {α : Type} (viol : α → Nat → Bool)
    (weights : List (OpNNQ × Nat)) (L : OpNNQ) (μ : HVDist α)
    (hprob : IsProbDist μ)
    (hdet : ∀ x : α, L ≤ detWeightedViol viol weights x) :
    L ≤ hvWeightedViol viol weights μ := by
  have h1 : L ≤ OpNNQ.mul OpNNQ.one L :=
    op_nnq_eqv_le (op_nnq_eqv_symm (op_nnq_one_mul_eqv L))
  have h2 : OpNNQ.mul OpNNQ.one L ≤ OpNNQ.mul (hvTotalWeight μ) L :=
    op_nnq_mul_le_right L (op_nnq_eqv_le (op_nnq_eqv_symm hprob))
  have h3 : OpNNQ.mul (hvTotalWeight μ) L ≤ hvExpect μ (detWeightedViol viol weights) :=
    op_hvExpect_const_le μ L (detWeightedViol viol weights) hdet
  have h4 : hvExpect μ (detWeightedViol viol weights) ≤ hvWeightedViol viol weights μ :=
    op_nnq_eqv_le (op_hvExpect_detWeightedViol_eqv viol weights μ)
  exact op_nnq_le_trans h1 (op_nnq_le_trans h2 (op_nnq_le_trans h3 h4))

theorem op_detWeightedViol_ones_ge_one (A : List (List Bool)) (b : List Bool)
    (supp : List Nat) (x : Nat → Bool)
    (hex : ∃ j, j ∈ supp ∧ rowViolated A b x j = true) :
    OpNNQ.one ≤ detWeightedViol (rowViolated A b) (supp.map (fun j => (OpNNQ.one, j))) x := by
  induction supp with
  | nil =>
    rcases hex with ⟨_, hmem, _⟩
    cases hmem
  | cons j rest ih =>
    rcases hex with ⟨j', hmem, hviol⟩
    cases hmem with
    | head =>
      change OpNNQ.one ≤
        OpNNQ.add (if rowViolated A b x j then OpNNQ.one else OpNNQ.zero)
                  (detWeightedViol (rowViolated A b) (rest.map (fun k => (OpNNQ.one, k))) x)
      rw [hviol]
      exact op_nnq_le_add_right OpNNQ.one _
    | tail _ hmem' =>
      change OpNNQ.one ≤
        OpNNQ.add (if rowViolated A b x j then OpNNQ.one else OpNNQ.zero)
                  (detWeightedViol (rowViolated A b) (rest.map (fun k => (OpNNQ.one, k))) x)
      exact op_nnq_le_trans (ih ⟨j', hmem', hviol⟩) (op_nnq_le_add_left _ _)

theorem op_hvWeightedViol_ones_le_support (A : List (List Bool)) (b : List Bool)
    (supp : List Nat) (μ : HVDist (Nat → Bool)) :
    hvWeightedViol (rowViolated A b) (supp.map (fun j => (OpNNQ.one, j))) μ ≤
      hvSupportViolSum A b supp μ := by
  induction supp with
  | nil => exact op_nnq_le_refl _
  | cons j rest ih =>
    exact op_nnq_add_le_add
      (op_nnq_eqv_le (op_nnq_one_mul_eqv (hvEventProb μ (fun x => rowViolated A b x j))))
      ih

/-- Theorem 3 (`F_2` Noncontextual Classical Hidden-Variable Exclusion):
    Under the null hypothesis of ANY noncontextual / non-disturbing finite
    classical hidden-variable probability distribution `μ` over global assignments
    `x : Nat → Bool`, a verified `F_2` dual witness (`checkF2Dual A b y = true`)
    forces the summed violation probability across `supp(y)` to satisfy
    `1 ≤ ∑_{j ∈ supp(y)} P_μ[row j violated]`.
    Simultaneously certifies Mermin-Peres (`|supp(y)| = 6`) and CHSH (`|supp(y)| = 4`). -/
theorem op_f2_hv_violation_ge_one
    (A : List (List Bool)) (b y : List Bool)
    (hdual : checkF2Dual A b y = true)
    (μ : HVDist (Nat → Bool)) (hprob : IsProbDist μ) :
    OpNNQ.one ≤ hvSupportViolSum A b (dualSupport y) μ := by
  have hdet : ∀ x : Nat → Bool,
      OpNNQ.one ≤
        detWeightedViol (rowViolated A b) ((dualSupport y).map (fun j => (OpNNQ.one, j))) x :=
    fun x => op_detWeightedViol_ones_ge_one A b (dualSupport y) x
      (op_f2_dual_witness_unsat A b y hdual x)
  have hfarkas := op_farkas_hv_lower_bound (rowViolated A b)
    ((dualSupport y).map (fun j => (OpNNQ.one, j))) OpNNQ.one μ hprob hdet
  exact op_nnq_le_trans hfarkas (op_hvWeightedViol_ones_le_support A b (dualSupport y) μ)

/-!
## Part II: Post-Commitment Anytime-Valid Contextuality Soundness
(Adaptive, Memory-Bearing, Noncontextual / Non-Disturbing Classical HV Null)
-/

theorem op_dual_support_pos (A : List (List Bool)) (b y : List Bool)
    (hdual : checkF2Dual A b y = true) : 0 < (dualSupport y).length := by
  rcases op_f2_dual_witness_unsat A b y hdual (fun _ => false) with ⟨_, hmem, _⟩
  cases hsupp : dualSupport y with
  | nil =>
    rw [hsupp] at hmem
    cases hmem
  | cons _ _ =>
    exact Nat.zero_lt_succ _

/-- Stake admissibility: `λ * (s - 1) ≤ s`, equivalently `λ ≤ s / (s - 1)` when `s ≥ 2`.
    This is the exact condition guaranteeing the losing wealth multiplier
    `1 + λ * (1 / s - 1) = 1 - λ * (s - 1) / s` is nonnegative. -/
def ValidStake (lam : OpNNQ) (s : Nat) : Prop :=
  lam.num * (s - 1) ≤ lam.den * s

/-- Exact rational wealth multiplier `1 + λ * (1 / s - Z)` for `Z ∈ {false, true}`:
    - `Z = false` (satisfied): `(λ.den * s + λ.num) / (λ.den * s) = 1 + λ / s`
    - `Z = true`  (violated):  `(λ.den * s - λ.num * (s - 1)) / (λ.den * s) = 1 - λ * (s - 1) / s` -/
def betMult (lam : OpNNQ) (s : Nat) (hs : 0 < s) (violated : Bool) : OpNNQ :=
  if violated then
    ⟨lam.den * s - lam.num * (s - 1), lam.den * s, Nat.mul_pos lam.den_pos hs⟩
  else
    ⟨lam.den * s + lam.num, lam.den * s, Nat.mul_pos lam.den_pos hs⟩

def sumOverSupp (supp : List Nat) (g : Nat → OpNNQ) : OpNNQ :=
  match supp with
  | [] => OpNNQ.zero
  | j :: rest => OpNNQ.add (g j) (sumOverSupp rest g)

def unifSuppExpect (supp : List Nat) (hs : 0 < supp.length) (g : Nat → OpNNQ) : OpNNQ :=
  OpNNQ.mul (OpNNQ.invNat supp.length hs) (sumOverSupp supp g)

/-- Exact one-step joint expectation when the adversary commits to a noncontextual /
    non-disturbing classical HV distribution `μ` over global assignments `x` BEFORE
    the Referee draws a private uniform context `j ~ Uniform(supp)`. -/
def jointStepExpect (μ : HVDist (Nat → Bool)) (supp : List Nat) (hs : 0 < supp.length)
    (f : (Nat → Bool) → Nat → OpNNQ) : OpNNQ :=
  hvExpect μ (fun x => unifSuppExpect supp hs (fun j => f x j))

theorem op_sumOverSupp_mul_left_eqv (supp : List Nat) (c : OpNNQ) (f : Nat → OpNNQ) :
    OpNNQ.eqv (OpNNQ.mul c (sumOverSupp supp f))
      (sumOverSupp supp (fun j => OpNNQ.mul c (f j))) := by
  induction supp with
  | nil => exact op_nnq_mul_zero_eqv c
  | cons j rest ih =>
    exact op_nnq_eqv_trans
      (op_nnq_mul_add_eqv c (f j) (sumOverSupp rest f))
      (op_nnq_add_eqv_add (a := OpNNQ.mul c (f j)) (b := OpNNQ.mul c (f j)) rfl ih)

theorem op_sumOverSupp_mono (supp : List Nat) (f g : Nat → OpNNQ)
    (hfg : ∀ j, f j ≤ g j) : sumOverSupp supp f ≤ sumOverSupp supp g := by
  induction supp with
  | nil => exact op_nnq_le_refl _
  | cons j rest ih => exact op_nnq_add_le_add (hfg j) ih

theorem op_hvEventProb_compl_eqv {α : Type} (μ : HVDist α) (ev : α → Bool) :
    OpNNQ.eqv (OpNNQ.add (hvEventProb μ (fun x => !(ev x))) (hvEventProb μ ev))
      (hvTotalWeight μ) := by
  induction μ with
  | nil => exact op_nnq_zero_add_eqv OpNNQ.zero
  | cons pair rest ih =>
    rcases pair with ⟨p, x⟩
    have hhead : OpNNQ.eqv
        (OpNNQ.add (if !(ev x) then p else OpNNQ.zero) (if ev x then p else OpNNQ.zero)) p := by
      cases ev x with
      | true => exact op_nnq_zero_add_eqv p
      | false => exact op_nnq_add_zero_eqv p
    exact op_nnq_eqv_trans
      (op_nnq_add4_swap_eqv (if !(ev x) then p else OpNNQ.zero)
        (hvEventProb rest (fun z => !(ev z)))
        (if ev x then p else OpNNQ.zero)
        (hvEventProb rest ev))
      (op_nnq_add_eqv_add hhead ih)

theorem op_support_sat_add_viol_eqv (A : List (List Bool)) (b : List Bool)
    (supp : List Nat) (μ : HVDist (Nat → Bool)) (hprob : IsProbDist μ) :
    OpNNQ.eqv (OpNNQ.add (hvSupportSatSum A b supp μ) (hvSupportViolSum A b supp μ))
      (OpNNQ.ofNat supp.length) := by
  induction supp with
  | nil => exact op_nnq_zero_add_eqv OpNNQ.zero
  | cons j rest ih =>
    have hhead : OpNNQ.eqv
        (OpNNQ.add (hvEventProb μ (fun x => !(rowViolated A b x j)))
                   (hvEventProb μ (fun x => rowViolated A b x j)))
        OpNNQ.one :=
      op_nnq_eqv_trans (op_hvEventProb_compl_eqv μ (fun x => rowViolated A b x j)) hprob
    have hsucc : OpNNQ.eqv (OpNNQ.add OpNNQ.one (OpNNQ.ofNat rest.length))
        (OpNNQ.ofNat (rest.length + 1)) := by
      change (1 * 1 + rest.length * 1) * 1 = (rest.length + 1) * (1 * 1)
      rw [Nat.mul_one, Nat.mul_one, Nat.mul_one, Nat.mul_one, Nat.add_comm]
    exact op_nnq_eqv_trans
      (op_nnq_add4_swap_eqv
        (hvEventProb μ (fun x => !(rowViolated A b x j)))
        (hvSupportSatSum A b rest μ)
        (hvEventProb μ (fun x => rowViolated A b x j))
        (hvSupportViolSum A b rest μ))
      (op_nnq_eqv_trans (op_nnq_add_eqv_add hhead ih) hsucc)

theorem op_fubini_hv_supp_eqv (μ : HVDist (Nat → Bool)) (supp : List Nat)
    (f : (Nat → Bool) → Nat → OpNNQ) :
    OpNNQ.eqv (hvExpect μ (fun x => sumOverSupp supp (fun j => f x j)))
      (sumOverSupp supp (fun j => hvExpect μ (fun x => f x j))) := by
  induction supp with
  | nil => exact op_hvExpect_zero_eqv μ
  | cons j rest ih =>
    exact op_nnq_eqv_trans
      (op_hvExpect_add_eqv μ (fun x => f x j) (fun x => sumOverSupp rest (fun k => f x k)))
      (op_nnq_add_eqv_add (a := hvExpect μ (fun x => f x j))
        (b := hvExpect μ (fun x => f x j)) rfl ih)

theorem op_hvExpect_bool_split_eqv {α : Type} (μ : HVDist α) (ev : α → Bool)
    (wWin wLose : OpNNQ) :
    OpNNQ.eqv (hvExpect μ (fun x => if ev x then wLose else wWin))
      (OpNNQ.add (OpNNQ.mul (hvEventProb μ (fun x => !(ev x))) wWin)
                 (OpNNQ.mul (hvEventProb μ ev) wLose)) := by
  induction μ with
  | nil =>
    exact op_nnq_eqv_symm (op_nnq_eqv_trans
      (op_nnq_add_eqv_add (op_nnq_zero_mul_eqv wWin) (op_nnq_zero_mul_eqv wLose))
      (op_nnq_zero_add_eqv OpNNQ.zero))
  | cons pair rest ih =>
    rcases pair with ⟨p, x⟩
    have hsplit : OpNNQ.eqv
        (OpNNQ.mul p (if ev x then wLose else wWin))
        (OpNNQ.add (OpNNQ.mul (if !(ev x) then p else OpNNQ.zero) wWin)
                   (OpNNQ.mul (if ev x then p else OpNNQ.zero) wLose)) := by
      cases ev x with
      | true =>
        exact op_nnq_eqv_symm (op_nnq_eqv_trans
          (op_nnq_add_eqv_add (op_nnq_zero_mul_eqv wWin) rfl)
          (op_nnq_zero_add_eqv (OpNNQ.mul p wLose)))
      | false =>
        exact op_nnq_eqv_symm (op_nnq_eqv_trans
          (op_nnq_add_eqv_add rfl (op_nnq_zero_mul_eqv wLose))
          (op_nnq_add_zero_eqv (OpNNQ.mul p wWin)))
    have hfac := op_nnq_add_eqv_add
      (op_nnq_eqv_symm (op_nnq_add_mul_eqv (if !(ev x) then p else OpNNQ.zero)
        (hvEventProb rest (fun z => !(ev z))) wWin))
      (op_nnq_eqv_symm (op_nnq_add_mul_eqv (if ev x then p else OpNNQ.zero)
        (hvEventProb rest ev) wLose))
    exact op_nnq_eqv_trans
      (op_nnq_add_eqv_add hsplit ih)
      (op_nnq_eqv_trans
        (op_nnq_add4_swap_eqv
          (OpNNQ.mul (if !(ev x) then p else OpNNQ.zero) wWin)
          (OpNNQ.mul (if ev x then p else OpNNQ.zero) wLose)
          (OpNNQ.mul (hvEventProb rest (fun z => !(ev z))) wWin)
          (OpNNQ.mul (hvEventProb rest ev) wLose))
        hfac)

theorem op_sumOverSupp_bet_eqv (A : List (List Bool)) (b : List Bool)
    (supp : List Nat) (μ : HVDist (Nat → Bool)) (wWin wLose : OpNNQ) :
    OpNNQ.eqv
      (sumOverSupp supp (fun j => hvExpect μ (fun x => if rowViolated A b x j then wLose else wWin)))
      (OpNNQ.add (OpNNQ.mul (hvSupportSatSum A b supp μ) wWin)
                 (OpNNQ.mul (hvSupportViolSum A b supp μ) wLose)) := by
  induction supp with
  | nil =>
    exact op_nnq_eqv_symm (op_nnq_eqv_trans
      (op_nnq_add_eqv_add (op_nnq_zero_mul_eqv wWin) (op_nnq_zero_mul_eqv wLose))
      (op_nnq_zero_add_eqv OpNNQ.zero))
  | cons j rest ih =>
    have hhead := op_hvExpect_bool_split_eqv μ (fun x => rowViolated A b x j) wWin wLose
    have hfac := op_nnq_add_eqv_add
      (op_nnq_eqv_symm (op_nnq_add_mul_eqv
        (hvEventProb μ (fun x => !(rowViolated A b x j))) (hvSupportSatSum A b rest μ) wWin))
      (op_nnq_eqv_symm (op_nnq_add_mul_eqv
        (hvEventProb μ (fun x => rowViolated A b x j)) (hvSupportViolSum A b rest μ) wLose))
    exact op_nnq_eqv_trans
      (op_nnq_add_eqv_add hhead ih)
      (op_nnq_eqv_trans
        (op_nnq_add4_swap_eqv
          (OpNNQ.mul (hvEventProb μ (fun x => !(rowViolated A b x j))) wWin)
          (OpNNQ.mul (hvEventProb μ (fun x => rowViolated A b x j)) wLose)
          (OpNNQ.mul (hvSupportSatSum A b rest μ) wWin)
          (OpNNQ.mul (hvSupportViolSum A b rest μ) wLose))
        hfac)

theorem op_bet_algebra_bound (lam S V : OpNNQ) (s : Nat) (hs : 0 < s)
    (hstake : ValidStake lam s)
    (hsum : OpNNQ.eqv (OpNNQ.add S V) (OpNNQ.ofNat s))
    (hV : OpNNQ.one ≤ V) :
    OpNNQ.mul (OpNNQ.invNat s hs)
      (OpNNQ.add (OpNNQ.mul S (betMult lam s hs false))
                 (OpNNQ.mul V (betMult lam s hs true))) ≤ OpNNQ.one := by
  have hSV : S.num * V.den + V.num * S.den = s * (S.den * V.den) := by
    change (S.num * V.den + V.num * S.den) * 1 = s * (S.den * V.den) at hsum
    rw [Nat.mul_one] at hsum
    exact hsum
  have hVle : V.den ≤ V.num := by
    change 1 * V.den ≤ V.num * 1 at hV
    rw [Nat.one_mul, Nat.mul_one] at hV
    exact hV
  have hD : (lam.den * s - lam.num * (s - 1)) + lam.num * (s - 1) = lam.den * s :=
    Nat.sub_add_cancel hstake
  have hs1 : (s - 1) + 1 = s := Nat.sub_add_cancel hs
  have hkey_core : (S.num * V.den) * lam.num + (V.num * S.den) * lam.num ≤
      (V.num * S.den) * (lam.num * (s - 1)) + (V.num * S.den) * lam.num := by
    have hL : (S.num * V.den) * lam.num + (V.num * S.den) * lam.num =
        (s * S.den * lam.num) * V.den := by
      rw [← Nat.add_mul, hSV, ← Nat.mul_assoc s S.den V.den,
          Nat.mul_assoc (s * S.den) V.den lam.num,
          Nat.mul_comm V.den lam.num,
          ← Nat.mul_assoc (s * S.den) lam.num V.den]
    have hR : (V.num * S.den) * (lam.num * (s - 1)) + (V.num * S.den) * lam.num =
        (s * S.den * lam.num) * V.num := by
      have hfac : (V.num * S.den) * (lam.num * (s - 1)) + (V.num * S.den) * lam.num =
          (V.num * S.den) * (lam.num * (s - 1) + lam.num * 1) := by
        rw [Nat.mul_add, Nat.mul_one]
      rw [hfac, ← Nat.mul_add lam.num (s - 1) 1, hs1,
          Nat.mul_comm (V.num * S.den) (lam.num * s),
          Nat.mul_comm lam.num s,
          Nat.mul_comm V.num S.den,
          ← Nat.mul_assoc (s * lam.num) S.den V.num,
          Nat.mul_assoc s lam.num S.den,
          Nat.mul_comm lam.num S.den,
          ← Nat.mul_assoc s S.den lam.num]
    rw [hL, hR]
    exact Nat.mul_le_mul_left (s * S.den * lam.num) hVle
  have hkey : (S.num * V.den) * lam.num ≤ (V.num * S.den) * (lam.num * (s - 1)) :=
    Nat.le_of_add_le_add_right hkey_core
  have hcore_plus :
      ((S.num * V.den) * (lam.den * s + lam.num) +
        (V.num * S.den) * (lam.den * s - lam.num * (s - 1))) +
        (V.num * S.den) * (lam.num * (s - 1)) ≤
      (s * (S.den * V.den) * (lam.den * s)) +
        (V.num * S.den) * (lam.num * (s - 1)) := by
    have hL :
        ((S.num * V.den) * (lam.den * s + lam.num) +
          (V.num * S.den) * (lam.den * s - lam.num * (s - 1))) +
          (V.num * S.den) * (lam.num * (s - 1)) =
        s * (S.den * V.den) * (lam.den * s) + (S.num * V.den) * lam.num := by
      rw [Nat.add_assoc, ← Nat.mul_add (V.num * S.den), hD,
          Nat.mul_add (S.num * V.den) (lam.den * s) lam.num,
          Nat.add_assoc,
          Nat.add_comm ((S.num * V.den) * lam.num) ((V.num * S.den) * (lam.den * s)),
          ← Nat.add_assoc, ← Nat.add_mul, hSV]
    rw [hL]
    exact Nat.add_le_add_left hkey (s * (S.den * V.den) * (lam.den * s))
  have hcore :
      (S.num * V.den) * (lam.den * s + lam.num) +
        (V.num * S.den) * (lam.den * s - lam.num * (s - 1)) ≤
      s * (S.den * V.den) * (lam.den * s) :=
    Nat.le_of_add_le_add_right hcore_plus
  change (1 * ((S.num * (lam.den * s + lam.num)) * (V.den * (lam.den * s)) +
        (V.num * (lam.den * s - lam.num * (s - 1))) * (S.den * (lam.den * s)))) * 1 ≤
      1 * (s * ((S.den * (lam.den * s)) * (V.den * (lam.den * s))))
  rw [Nat.one_mul, Nat.mul_one, Nat.one_mul]
  have hLHS :
      (S.num * (lam.den * s + lam.num)) * (V.den * (lam.den * s)) +
        (V.num * (lam.den * s - lam.num * (s - 1))) * (S.den * (lam.den * s)) =
      ((S.num * V.den) * (lam.den * s + lam.num) +
        (V.num * S.den) * (lam.den * s - lam.num * (s - 1))) * (lam.den * s) := by
    rw [Nat.add_mul]
    have t1 : (S.num * (lam.den * s + lam.num)) * (V.den * (lam.den * s)) =
        (S.num * V.den) * (lam.den * s + lam.num) * (lam.den * s) := by
      rw [Nat.mul_assoc S.num (lam.den * s + lam.num),
          Nat.mul_left_comm (lam.den * s + lam.num) V.den (lam.den * s),
          ← Nat.mul_assoc S.num V.den,
          ← Nat.mul_assoc (S.num * V.den)]
    have t2 : (V.num * (lam.den * s - lam.num * (s - 1))) * (S.den * (lam.den * s)) =
        (V.num * S.den) * (lam.den * s - lam.num * (s - 1)) * (lam.den * s) := by
      rw [Nat.mul_assoc V.num (lam.den * s - lam.num * (s - 1)),
          Nat.mul_left_comm (lam.den * s - lam.num * (s - 1)) S.den (lam.den * s),
          ← Nat.mul_assoc V.num S.den,
          ← Nat.mul_assoc (V.num * S.den)]
    rw [t1, t2]
  have hRHS :
      s * ((S.den * (lam.den * s)) * (V.den * (lam.den * s))) =
      (s * (S.den * V.den) * (lam.den * s)) * (lam.den * s) := by
    rw [Nat.mul_assoc S.den (lam.den * s),
        Nat.mul_left_comm (lam.den * s) V.den (lam.den * s),
        ← Nat.mul_assoc S.den V.den,
        ← Nat.mul_assoc (S.den * V.den),
        ← Nat.mul_assoc s ((S.den * V.den) * (lam.den * s)),
        ← Nat.mul_assoc s (S.den * V.den) (lam.den * s)]
  rw [hLHS, hRHS]
  exact Nat.mul_le_mul_right (lam.den * s) hcore

/-- Theorem 4 (One-Step Contextuality Betting Supermartingale):
    Under ANY noncontextual / non-disturbing classical hidden-variable probability
    distribution `μ` over global assignments `x : Nat → Bool` chosen BEFORE the
    Referee's private uniform context draw `j ~ Uniform(supp(y))`, for any
    verified `F_2` dual obstruction `checkF2Dual A b y = true` and any admissible
    stake `λ` (`ValidStake λ |supp(y)|`, i.e., `λ ≤ s / (s - 1)` for `s ≥ 2`),
    the exact wealth multiplier `1 + λ * (1 / s - Z)` is nonnegative and satisfies
    `E_{x ~ μ, j ~ Uniform(supp(y))}[1 + λ * (1 / s - Z)] ≤ 1`. -/
theorem op_contextuality_bet_step_supermartingale
    (A : List (List Bool)) (b y : List Bool)
    (hdual : checkF2Dual A b y = true)
    (lam : OpNNQ)
    (hstake : ValidStake lam (dualSupport y).length)
    (μ : HVDist (Nat → Bool)) (hprob : IsProbDist μ) :
    jointStepExpect μ (dualSupport y) (op_dual_support_pos A b y hdual)
      (fun x j => betMult lam (dualSupport y).length (op_dual_support_pos A b y hdual)
        (rowViolated A b x j))
      ≤ OpNNQ.one := by
  let supp := dualSupport y
  let hs := op_dual_support_pos A b y hdual
  let wWin := betMult lam supp.length hs false
  let wLose := betMult lam supp.length hs true
  have hpull : OpNNQ.eqv
      (jointStepExpect μ supp hs
        (fun x j => betMult lam supp.length hs (rowViolated A b x j)))
      (OpNNQ.mul (OpNNQ.invNat supp.length hs)
        (hvExpect μ (fun x =>
          sumOverSupp supp (fun j => if rowViolated A b x j then wLose else wWin)))) :=
    op_nnq_eqv_symm (op_hvExpect_mul_left_eqv μ (OpNNQ.invNat supp.length hs)
      (fun x => sumOverSupp supp (fun j => if rowViolated A b x j then wLose else wWin)))
  have hfub := op_nnq_mul_eqv_left (OpNNQ.invNat supp.length hs)
    (op_fubini_hv_supp_eqv μ supp (fun x j => if rowViolated A b x j then wLose else wWin))
  have hsplit := op_nnq_mul_eqv_left (OpNNQ.invNat supp.length hs)
    (op_sumOverSupp_bet_eqv A b supp μ wWin wLose)
  have hsum := op_support_sat_add_viol_eqv A b supp μ hprob
  have hV := op_f2_hv_violation_ge_one A b y hdual μ hprob
  have halg := op_bet_algebra_bound lam
    (hvSupportSatSum A b supp μ) (hvSupportViolSum A b supp μ) supp.length hs hstake hsum hV
  exact op_nnq_le_trans
    (op_nnq_eqv_le (op_nnq_eqv_trans hpull (op_nnq_eqv_trans hfub hsplit)))
    halg

/-! ### Adaptive Memory-Bearing Classical HV Adversary & Anytime-Valid Ville Soundness -/

/-- An arbitrary finite-horizon adaptive, memory-bearing, noncontextual /
    non-disturbing classical hidden-variable adversary over global assignments
    `x : Nat → Bool`.
    At every history node `h`:
    - either the trial stops (`stop`), or
    - BEFORE the Referee draws its private uniform context coin `j ∈ supp(y)`,
      the adversary chooses ANY classical probability distribution `dist` over
      global assignments `x` (`IsProbDist dist`), and after `(x, j)` is realized,
      adapts its continuation arbitrarily via `next x j`. -/
inductive AdaptiveHV : Nat → Type where
  | stop {N : Nat} : AdaptiveHV N
  | step {N : Nat}
      (dist : HVDist (Nat → Bool))
      (hprob : IsProbDist dist)
      (next : (Nat → Bool) → Nat → AdaptiveHV N) : AdaptiveHV (N + 1)

/-- Exact crossing probability `P[∃ t ≤ N, M_t ≥ thresh]` starting at wealth `w`,
    under an adaptive memory-bearing noncontextual classical HV strategy. -/
def ctxCrossingProb
    (A : List (List Bool)) (b : List Bool)
    (supp : List Nat) (hs : 0 < supp.length)
    (lam thresh : OpNNQ) : (N : Nat) → AdaptiveHV N → OpNNQ → OpNNQ
  | _, .stop, w =>
      if thresh ≤ w then OpNNQ.one else OpNNQ.zero
  | _ + 1, .step dist _ next, w =>
      if thresh ≤ w then OpNNQ.one
      else jointStepExpect dist supp hs (fun x j =>
        ctxCrossingProb A b supp hs lam thresh _ (next x j)
          (OpNNQ.mul w (betMult lam supp.length hs (rowViolated A b x j))))

theorem op_jointStepExpect_mono (μ : HVDist (Nat → Bool)) (supp : List Nat) (hs : 0 < supp.length)
    (f g : (Nat → Bool) → Nat → OpNNQ) (hfg : ∀ x j, f x j ≤ g x j) :
    jointStepExpect μ supp hs f ≤ jointStepExpect μ supp hs g :=
  op_hvExpect_mono μ _ _ (fun x =>
    op_nnq_mul_le_left (OpNNQ.invNat supp.length hs)
      (op_sumOverSupp_mono supp _ _ (fun j => hfg x j)))

theorem op_jointStepExpect_mul_left_eqv (μ : HVDist (Nat → Bool)) (supp : List Nat)
    (hs : 0 < supp.length) (c : OpNNQ) (f : (Nat → Bool) → Nat → OpNNQ) :
    OpNNQ.eqv (OpNNQ.mul c (jointStepExpect μ supp hs f))
      (jointStepExpect μ supp hs (fun x j => OpNNQ.mul c (f x j))) := by
  have h1 := op_hvExpect_mul_left_eqv μ c (fun x => unifSuppExpect supp hs (fun j => f x j))
  have h2 : ∀ x, OpNNQ.eqv
      (OpNNQ.mul c (unifSuppExpect supp hs (fun j => f x j)))
      (unifSuppExpect supp hs (fun j => OpNNQ.mul c (f x j))) := by
    intro x
    have ha : OpNNQ.eqv
        (OpNNQ.mul c (OpNNQ.mul (OpNNQ.invNat supp.length hs) (sumOverSupp supp (fun j => f x j))))
        (OpNNQ.mul (OpNNQ.invNat supp.length hs) (OpNNQ.mul c (sumOverSupp supp (fun j => f x j)))) :=
      op_nnq_eqv_trans
        (op_nnq_eqv_symm (op_nnq_mul_assoc_eqv c (OpNNQ.invNat supp.length hs) _))
        (op_nnq_eqv_trans
          (op_nnq_mul_eqv_right _ (op_nnq_mul_comm_eqv c (OpNNQ.invNat supp.length hs)))
          (op_nnq_mul_assoc_eqv (OpNNQ.invNat supp.length hs) c _))
    exact op_nnq_eqv_trans ha
      (op_nnq_mul_eqv_left (OpNNQ.invNat supp.length hs)
        (op_sumOverSupp_mul_left_eqv supp c (fun j => f x j)))
  have h3 : OpNNQ.eqv
      (hvExpect μ (fun x => OpNNQ.mul c (unifSuppExpect supp hs (fun j => f x j))))
      (hvExpect μ (fun x => unifSuppExpect supp hs (fun j => OpNNQ.mul c (f x j)))) :=
    Nat.le_antisymm
      (op_hvExpect_mono μ _ _ (fun x => op_nnq_eqv_le (h2 x)))
      (op_hvExpect_mono μ _ _ (fun x => op_nnq_eqv_le (op_nnq_eqv_symm (h2 x))))
  exact op_nnq_eqv_trans h1 h3

theorem op_ctx_ville_general
    (A : List (List Bool)) (b y : List Bool)
    (hdual : checkF2Dual A b y = true)
    (lam thresh : OpNNQ)
    (hstake : ValidStake lam (dualSupport y).length)
    (N : Nat) (tree : AdaptiveHV N) (w : OpNNQ) :
    OpNNQ.mul thresh
      (ctxCrossingProb A b (dualSupport y) (op_dual_support_pos A b y hdual)
        lam thresh N tree w) ≤ w := by
  induction N generalizing w with
  | zero =>
    cases tree with
    | stop =>
      unfold ctxCrossingProb
      split
      · rename_i hge
        exact op_nnq_le_trans (op_nnq_eqv_le (op_nnq_mul_one_eqv thresh)) hge
      · exact op_nnq_le_trans (op_nnq_eqv_le (op_nnq_mul_zero_eqv thresh)) (op_nnq_zero_le w)
  | succ k ih =>
    cases tree with
    | stop =>
      unfold ctxCrossingProb
      split
      · rename_i hge
        exact op_nnq_le_trans (op_nnq_eqv_le (op_nnq_mul_one_eqv thresh)) hge
      · exact op_nnq_le_trans (op_nnq_eqv_le (op_nnq_mul_zero_eqv thresh)) (op_nnq_zero_le w)
    | step dist hprob next =>
      unfold ctxCrossingProb
      by_cases hge : thresh ≤ w
      · simp only [hge, ↓reduceIte]
        exact op_nnq_le_trans (op_nnq_eqv_le (op_nnq_mul_one_eqv thresh)) hge
      · simp only [hge, ↓reduceIte]
        let supp := dualSupport y
        let hs := op_dual_support_pos A b y hdual
        have h1 : OpNNQ.mul thresh
            (jointStepExpect dist supp hs (fun x j =>
              ctxCrossingProb A b supp hs lam thresh k (next x j)
                (OpNNQ.mul w (betMult lam supp.length hs (rowViolated A b x j))))) ≤
            jointStepExpect dist supp hs (fun x j =>
              OpNNQ.mul thresh
                (ctxCrossingProb A b supp hs lam thresh k (next x j)
                  (OpNNQ.mul w (betMult lam supp.length hs (rowViolated A b x j))))) :=
          op_nnq_eqv_le (op_jointStepExpect_mul_left_eqv dist supp hs thresh _)
        have h2 : jointStepExpect dist supp hs (fun x j =>
              OpNNQ.mul thresh
                (ctxCrossingProb A b supp hs lam thresh k (next x j)
                  (OpNNQ.mul w (betMult lam supp.length hs (rowViolated A b x j))))) ≤
            jointStepExpect dist supp hs (fun x j =>
              OpNNQ.mul w (betMult lam supp.length hs (rowViolated A b x j))) :=
          op_jointStepExpect_mono dist supp hs _ _ (fun x j =>
            ih (next x j) (OpNNQ.mul w (betMult lam supp.length hs (rowViolated A b x j))))
        have h3 : jointStepExpect dist supp hs (fun x j =>
              OpNNQ.mul w (betMult lam supp.length hs (rowViolated A b x j))) ≤
            OpNNQ.mul w (jointStepExpect dist supp hs (fun x j =>
              betMult lam supp.length hs (rowViolated A b x j))) :=
          op_nnq_eqv_le (op_nnq_eqv_symm (op_jointStepExpect_mul_left_eqv dist supp hs w _))
        have h4 : OpNNQ.mul w (jointStepExpect dist supp hs (fun x j =>
              betMult lam supp.length hs (rowViolated A b x j))) ≤
            OpNNQ.mul w OpNNQ.one :=
          op_nnq_mul_le_left w
            (op_contextuality_bet_step_supermartingale A b y hdual lam hstake dist hprob)
        have h5 : OpNNQ.mul w OpNNQ.one ≤ w :=
          op_nnq_eqv_le (op_nnq_mul_one_eqv w)
        exact op_nnq_le_trans h1
          (op_nnq_le_trans h2 (op_nnq_le_trans h3 (op_nnq_le_trans h4 h5)))

/-- Theorem 5 (Post-Commitment Anytime-Valid Contextuality Soundness / Ville's Inequality):
    Under ANY adaptive, memory-bearing, noncontextual / non-disturbing classical
    hidden-variable adversary `tree : AdaptiveHV N` (choosing any classical distribution
    `μ_h` over global assignments `x` at every history node `h` before the Referee's
    private uniform context coin `j ~ Uniform(supp(y))`), starting from unit wealth
    `M_0 = 1`, for ANY stopping threshold `thresh` (e.g. `1 / α`) and ANY admissible
    committed stake `λ`:
      `thresh * P[∃ t ≤ N, M_t ≥ thresh] ≤ 1`. -/
theorem op_contextuality_ville_soundness
    (A : List (List Bool)) (b y : List Bool)
    (hdual : checkF2Dual A b y = true)
    (lam thresh : OpNNQ)
    (hstake : ValidStake lam (dualSupport y).length)
    (N : Nat) (tree : AdaptiveHV N) :
    OpNNQ.mul thresh
      (ctxCrossingProb A b (dualSupport y) (op_dual_support_pos A b y hdual)
        lam thresh N tree OpNNQ.one) ≤ OpNNQ.one :=
  op_ctx_ville_general A b y hdual lam thresh hstake N tree OpNNQ.one

/-!
## Part III: Passive-vs-Active Separation & Committed Open-Loop Null Bound
-/

/-- An operational world with internal state `S`, observation space `O`,
    and deterministic transition kernel `step : S → Nat → S`. Action `0` is
    passive / idle observation; `action ≠ 0` is an active intervention. -/
structure OpWorld (S O : Type) where
  init : S
  obs : S → O
  step : S → Nat → S

def runTraceFrom {S O : Type} (w : OpWorld S O) : S → List Nat → List O
  | s, [] => [w.obs s]
  | s, a :: rest => w.obs s :: runTraceFrom w (w.step s a) rest

def runTrace {S O : Type} (w : OpWorld S O) (actions : List Nat) : List O :=
  runTraceFrom w w.init actions

def passiveTrace {S O : Type} (w : OpWorld S O) (H : Nat) : List O :=
  runTrace w (List.replicate H 0)

/-- World 0: evolving passive clock `(t, b) ↦ (t + 1, b)` on both idle (`0`) and
    active intervention (`a ≠ 0`); active bit is uncontrollable (`activeLaw = false`). -/
def passiveBlindWorld0 : OpWorld (Nat × Bool) (Nat × Bool) where
  init := (0, false)
  obs s := s
  step s _ := (s.1 + 1, s.2)

/-- World 1: identical evolving passive clock `(t, b) ↦ (t + 1, b)` on idle (`0`),
    but active intervention (`a ≠ 0`) toggles the channel `(t, b) ↦ (t + 1, !b)`
    (`activeLaw = true`). -/
def passiveBlindWorld1 : OpWorld (Nat × Bool) (Nat × Bool) where
  init := (0, false)
  obs s := s
  step s a := if a == 0 then (s.1 + 1, s.2) else (s.1 + 1, !s.2)

/-- True active operational law: the channel response to a single active
    intervention (`action = 1`) from `init`. -/
def activeLaw (w : OpWorld (Nat × Bool) (Nat × Bool)) : Bool :=
  (w.obs (w.step w.init 1)).2

/-- Average classification error across `{W_0, W_1}` for an arbitrary (possibly
    randomized) passive-only classifier `D : List (Nat × Bool) → OpNNQ` outputting
    `P(predict activeLaw = true | passiveTrace)`. -/
def passiveRandErr (D : List (Nat × Bool) → OpNNQ) (H : Nat) : OpNNQ :=
  OpNNQ.mul (OpNNQ.invNat 2 Nat.zero_lt_two)
    (OpNNQ.add
      (D (passiveTrace passiveBlindWorld0 H))
      (OpNNQ.sub OpNNQ.one (D (passiveTrace passiveBlindWorld1 H))))

theorem op_passive_traces_eq_from (H : Nat) (s : Nat × Bool) :
    runTraceFrom passiveBlindWorld0 s (List.replicate H 0) =
      runTraceFrom passiveBlindWorld1 s (List.replicate H 0) := by
  induction H generalizing s with
  | zero => rfl
  | succ k ih =>
    change s :: runTraceFrom passiveBlindWorld0 (s.1 + 1, s.2) (List.replicate k 0) =
      s :: runTraceFrom passiveBlindWorld1 (s.1 + 1, s.2) (List.replicate k 0)
    rw [ih (s.1 + 1, s.2)]

/-- Theorem 6 (Passive-vs-Active Operational Separation):
    The explicit pair `(passiveBlindWorld0, passiveBlindWorld1)` satisfies:
    1. Identical passive observation traces at EVERY horizon `H`,
    2. Opposite active laws (distinguished with 0 error by 1 active tick `action = 1`),
    3. Every passive-only (possibly randomized) classifier `D` suffers average error
       at least `1 / 2` across `{W_0, W_1}` at every horizon `H`. -/
theorem op_passive_blindness_lower_bound
    (H : Nat) (D : List (Nat × Bool) → OpNNQ)
    (hvalid : ∀ tr, D tr ≤ OpNNQ.one) :
    passiveTrace passiveBlindWorld0 H = passiveTrace passiveBlindWorld1 H ∧
    activeLaw passiveBlindWorld0 ≠ activeLaw passiveBlindWorld1 ∧
    OpNNQ.invNat 2 Nat.zero_lt_two ≤ passiveRandErr D H := by
  have htr : passiveTrace passiveBlindWorld0 H = passiveTrace passiveBlindWorld1 H :=
    op_passive_traces_eq_from H (0, false)
  refine ⟨htr, ?_, ?_⟩
  · intro hne
    cases hne
  · unfold passiveRandErr
    rw [htr]
    have hsum : OpNNQ.eqv
        (OpNNQ.add (D (passiveTrace passiveBlindWorld1 H))
          (OpNNQ.sub OpNNQ.one (D (passiveTrace passiveBlindWorld1 H))))
        OpNNQ.one :=
      op_nnq_add_sub_one_eqv (hvalid (passiveTrace passiveBlindWorld1 H))
    have hmul : OpNNQ.eqv
        (OpNNQ.mul (OpNNQ.invNat 2 Nat.zero_lt_two)
          (OpNNQ.add (D (passiveTrace passiveBlindWorld1 H))
            (OpNNQ.sub OpNNQ.one (D (passiveTrace passiveBlindWorld1 H)))))
        (OpNNQ.invNat 2 Nat.zero_lt_two) :=
      op_nnq_eqv_trans
        (op_nnq_mul_eqv_left (OpNNQ.invNat 2 Nat.zero_lt_two) hsum)
        (op_nnq_mul_one_eqv (OpNNQ.invNat 2 Nat.zero_lt_two))
    exact op_nnq_eqv_le (op_nnq_eqv_symm hmul)

/-! ### Per-Target Unseen Pool Collision Bound & Sequential Open-Loop Null Bound -/

inductive Distinct : List Nat → Prop where
  | nil : Distinct []
  | cons {a : Nat} {l : List Nat} : a ∉ l → Distinct l → Distinct (a :: l)

def countEq (pred : Nat) : List Nat → Nat
  | [] => 0
  | a :: rest => (if a == pred then 1 else 0) + countEq pred rest

theorem op_countEq_zero_of_not_mem (pred : Nat) (l : List Nat) (h : pred ∉ l) :
    countEq pred l = 0 := by
  induction l with
  | nil => rfl
  | cons a rest ih =>
    have hne : (a == pred) = false := by
      cases heq : (a == pred) with
      | false => rfl
      | true =>
        have hEq : a = pred := by simpa using heq
        subst hEq
        exact False.elim (h (List.Mem.head _))
    have hnot : pred ∉ rest := fun hm => h (List.Mem.tail _ hm)
    change (if a == pred then 1 else 0) + countEq pred rest = 0
    rw [hne, ih hnot]
    rfl

theorem op_countEq_le_one (pred : Nat) (l : List Nat) (hd : Distinct l) :
    countEq pred l ≤ 1 := by
  induction hd with
  | nil => exact Nat.zero_le 1
  | @cons a rest ha _ ih =>
    change (if a == pred then 1 else 0) + countEq pred rest ≤ 1
    cases heq : (a == pred) with
    | true =>
      have hEq : a = pred := by simpa using heq
      subst hEq
      rw [op_countEq_zero_of_not_mem a rest ha]
      exact Nat.le_refl 1
    | false =>
      simpa using ih

/-- Uniform collision probability between a fixed predicted state `pred` and an
    unseen target drawn uniformly from `targets` (of size `M = targets.length > 0`). -/
def blindHitProb (targets : List Nat) (hM : 0 < targets.length) (pred : Nat) : OpNNQ :=
  ⟨countEq pred targets, targets.length, hM⟩

/-- Any target-independent (possibly randomized) pre-committed open-loop plan
    distribution `planDist` (`IsProbDist planDist`) hits a uniformly drawn target
    from a `Distinct` unseen pool `targets` of size `M` with probability `≤ 1 / M`. -/
theorem op_blind_plan_hit_le_inv
    (targets : List Nat) (hM : 0 < targets.length) (hd : Distinct targets)
    (planDist : HVDist Nat) (hprob : IsProbDist planDist) :
    hvExpect planDist (blindHitProb targets hM) ≤ OpNNQ.invNat targets.length hM := by
  have hpoint : ∀ pred : Nat, blindHitProb targets hM pred ≤ OpNNQ.invNat targets.length hM := by
    intro pred
    change countEq pred targets * targets.length ≤ 1 * targets.length
    exact Nat.mul_le_mul_right targets.length (op_countEq_le_one pred targets hd)
  have h1 : hvExpect planDist (blindHitProb targets hM) ≤
      hvExpect planDist (fun _ => OpNNQ.invNat targets.length hM) :=
    op_hvExpect_mono planDist _ _ hpoint
  have h2 : hvExpect planDist (fun _ => OpNNQ.invNat targets.length hM) ≤
      OpNNQ.mul (hvTotalWeight planDist) (OpNNQ.invNat targets.length hM) := by
    clear h1 hprob
    induction planDist with
    | nil => exact op_nnq_eqv_le (op_nnq_eqv_symm (op_nnq_zero_mul_eqv _))
    | cons pair rest ih =>
      rcases pair with ⟨p, _⟩
      exact op_nnq_le_trans
        (op_nnq_add_le_add (op_nnq_le_refl _) ih)
        (op_nnq_eqv_le (op_nnq_eqv_symm (op_nnq_add_mul_eqv p (hvTotalWeight rest) _)))
  have h3 : OpNNQ.mul (hvTotalWeight planDist) (OpNNQ.invNat targets.length hM) ≤
      OpNNQ.mul OpNNQ.one (OpNNQ.invNat targets.length hM) :=
    op_nnq_mul_le_right _ (op_nnq_eqv_le hprob)
  have h4 := op_nnq_eqv_le (op_nnq_one_mul_eqv (OpNNQ.invNat targets.length hM))
  exact op_nnq_le_trans h1 (op_nnq_le_trans h2 (op_nnq_le_trans h3 h4))

mutual
/-- A `K`-round sequential unseen-target open-loop challenge tree on a continuing
    scarred substrate (each round branches over outcomes `(prob, hit, next)`). -/
inductive OpenLoopChallenge : Nat → Type where
  | done : OpenLoopChallenge 0
  | round {k : Nat} (outcomes : OpenLoopOutcomes k) : OpenLoopChallenge (k + 1)

inductive OpenLoopOutcomes : Nat → Type where
  | nil {k : Nat} : OpenLoopOutcomes k
  | cons {k : Nat} (prob : OpNNQ) (hit : Bool) (child : OpenLoopChallenge k)
      (rest : OpenLoopOutcomes k) : OpenLoopOutcomes k
end

def roundHitMass : {k : Nat} → OpenLoopOutcomes k → OpNNQ
  | _, .nil => OpNNQ.zero
  | _, .cons p hit _ rest =>
      OpNNQ.add (if hit then p else OpNNQ.zero) (roundHitMass rest)

mutual
def OpenLoopBounded (bound : OpNNQ) : {K : Nat} → OpenLoopChallenge K → Prop
  | 0, .done => True
  | _ + 1, .round outcomes =>
      roundHitMass outcomes ≤ bound ∧ OpenLoopOutcomesBounded bound outcomes

def OpenLoopOutcomesBounded (bound : OpNNQ) : {k : Nat} → OpenLoopOutcomes k → Prop
  | _, .nil => True
  | _, .cons _ _ child rest =>
      OpenLoopBounded bound child ∧ OpenLoopOutcomesBounded bound rest
end

mutual
def openLoopPassAllProb : {K : Nat} → OpenLoopChallenge K → OpNNQ
  | 0, .done => OpNNQ.one
  | _ + 1, .round outcomes => openLoopOutcomesPassProb outcomes

def openLoopOutcomesPassProb : {k : Nat} → OpenLoopOutcomes k → OpNNQ
  | _, .nil => OpNNQ.zero
  | _, .cons p hit child rest =>
      OpNNQ.add
        (if hit then OpNNQ.mul p (openLoopPassAllProb child) else OpNNQ.zero)
        (openLoopOutcomesPassProb rest)
end

mutual
/-- Theorem 7 (Committed Sequential Open-Loop Null Bound):
    Any pre-committed open-loop strategy facing `K` sequential unseen targets on a
    continuing substrate, with per-target conditional collision probability at most
    `1 / M` at every history node (`OpenLoopBounded (1 / M) ch`), passes all `K`
    sequential unseen targets first-shot with probability at most `(1 / M)^K`. -/
theorem op_committed_open_loop_null_bound
    (M : Nat) (hM : 0 < M) :
    ∀ (K : Nat) (ch : OpenLoopChallenge K),
      OpenLoopBounded (OpNNQ.invNat M hM) ch →
      openLoopPassAllProb ch ≤ OpNNQ.pow (OpNNQ.invNat M hM) K
  | 0, .done, _ => op_nnq_le_refl OpNNQ.one
  | k + 1, .round outcomes, ⟨hhit, hsub⟩ =>
      op_nnq_le_trans
        (op_committed_open_loop_outcomes_bound M hM k outcomes hsub)
        (op_nnq_mul_le_right (OpNNQ.pow (OpNNQ.invNat M hM) k) hhit)

theorem op_committed_open_loop_outcomes_bound
    (M : Nat) (hM : 0 < M) :
    ∀ (k : Nat) (outcomes : OpenLoopOutcomes k),
      OpenLoopOutcomesBounded (OpNNQ.invNat M hM) outcomes →
      openLoopOutcomesPassProb outcomes ≤
        OpNNQ.mul (roundHitMass outcomes) (OpNNQ.pow (OpNNQ.invNat M hM) k)
  | _, .nil, _ => op_nnq_zero_le _
  | k, .cons p hit child rest, ⟨hchild, hrest⟩ => by
      have hhead :
          (if hit then OpNNQ.mul p (openLoopPassAllProb child) else OpNNQ.zero) ≤
          OpNNQ.mul (if hit then p else OpNNQ.zero) (OpNNQ.pow (OpNNQ.invNat M hM) k) := by
        cases hit with
        | true =>
          exact op_nnq_mul_le_left p (op_committed_open_loop_null_bound M hM k child hchild)
        | false =>
          exact op_nnq_zero_le _
      have htail := op_committed_open_loop_outcomes_bound M hM k rest hrest
      exact op_nnq_le_trans
        (op_nnq_add_le_add hhead htail)
        (op_nnq_eqv_le (op_nnq_eqv_symm
          (op_nnq_add_mul_eqv (if hit then p else OpNNQ.zero) (roundHitMass rest)
            (OpNNQ.pow (OpNNQ.invNat M hM) k))))
end

end ApedpChecked.OpDisc
