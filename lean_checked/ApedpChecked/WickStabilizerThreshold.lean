/-!
# Wick-Renormalized Nonlinear Stabilizers & Fault-Tolerant Adaptive Threshold

Pure Core Lean 4 formalization under `lean_checked/ApedpChecked/`:
- ZERO custom axioms, ZERO `sorry`, ZERO `native_decide`, ZERO `unsafe`/`opaque`.
- Universally quantified over all integer signals, all finite-support integer
  noise distributions (moments `m1..m4`), all finite-horizon discrete rational
  adaptive policy trees assuming `ValidEProcess`, and chain union bounds of depth
  `D`. Does NOT formalize continuous measure theory, matrix whitening / generalized
  eigenvalues, rank-3 PSD covariance, or Chernoff `m = O(log(D / alpha))` decay.
- Kernel-checked by `scripts/check_lean_checked.py --require-lean` with Lean 4.24.0.
-/

namespace ApedpChecked.Wick

/-!
## Part I: Exact Algebraic Theory of Wick-Renormalized Nonlinear Stabilizers

We represent any finite-support discrete noise distribution by a list of
`(weight, value)` integer pairs `(w_i, e_i)` whose total weight is `W = ∑ w_i`.
Clearing rational denominators represents every rational finite-support
distribution exactly with zero floating-point approximation and zero custom axioms.
-/

abbrev Dist := List (Int × Int)

def totalWeight : Dist → Int
  | [] => 0
  | (w, _) :: rest => w + totalWeight rest

def expSum (d : Dist) (g : Int → Int) : Int :=
  match d with
  | [] => 0
  | (w, e) :: rest => w * g e + expSum rest g

def m1 (d : Dist) : Int := expSum d (fun e => e)
def m2 (d : Dist) : Int := expSum d (fun e => e * e)
def m3 (d : Dist) : Int := expSum d (fun e => e * e * e)
def m4 (d : Dist) : Int := expSum d (fun e => e * e * e * e)

/-! ### Linearity of `expSum` -/

theorem expSum_const (d : Dist) (c : Int) :
    expSum d (fun _ => c) = totalWeight d * c := by
  induction d with
  | nil => simp [expSum, totalWeight]
  | cons p rest ih =>
    rcases p with ⟨w, e⟩
    simp only [expSum, totalWeight, ih]
    grind

theorem expSum_add (d : Dist) (g h : Int → Int) :
    expSum d (fun e => g e + h e) = expSum d g + expSum d h := by
  induction d with
  | nil => simp [expSum]
  | cons p rest ih =>
    rcases p with ⟨w, e⟩
    simp only [expSum, ih]
    grind

theorem expSum_sub (d : Dist) (g h : Int → Int) :
    expSum d (fun e => g e - h e) = expSum d g - expSum d h := by
  induction d with
  | nil => simp [expSum]
  | cons p rest ih =>
    rcases p with ⟨w, e⟩
    simp only [expSum, ih]
    grind

theorem expSum_mul_left (d : Dist) (c : Int) (g : Int → Int) :
    expSum d (fun e => c * g e) = c * expSum d g := by
  induction d with
  | nil => simp [expSum]
  | cons p rest ih =>
    rcases p with ⟨w, e⟩
    simp only [expSum, ih]
    grind

/-! ### Exact Wick-Hermite / Appell Polynomial Definitions -/

def wick0 (_y : Int) : Int := 1
def wick1 (y : Int) : Int := y
def wick2 (s2 y : Int) : Int := y * y - s2
def wick3 (s2 k3 y : Int) : Int := y * y * y - 3 * s2 * y - k3
def wick4 (s2 k3 m4v y : Int) : Int :=
  y * y * y * y - 6 * s2 * (y * y) - 4 * k3 * y + (6 * s2 * s2 - m4v)

/-! ### Theorem 1A: Exact Zero-Bias Identities (Degrees 0, 1, 2, 3, 4) -/

theorem wick0_unbiased (d : Dist) (f : Int) :
    expSum d (fun e => wick0 (f + e)) = totalWeight d * 1 := by
  simpa [wick0] using expSum_const d 1

theorem wick1_unbiased (d : Dist) (f : Int) (hm1 : m1 d = 0) :
    expSum d (fun e => wick1 (f + e)) = totalWeight d * f := by
  unfold wick1
  rw [expSum_add, expSum_const]
  change totalWeight d * f + m1 d = totalWeight d * f
  omega

theorem expSum_sq_shift (d : Dist) (f : Int) :
    expSum d (fun e => (f + e) * (f + e)) =
      totalWeight d * (f * f) + 2 * f * m1 d + m2 d := by
  have hfun : (fun e => (f + e) * (f + e)) =
      (fun e => f * f + 2 * f * e + e * e) := by
    funext e; grind
  rw [hfun, expSum_add, expSum_add, expSum_const, expSum_mul_left]
  rfl

/-- Proof of the naive nonlinear bias obstruction: under any positive noise variance
    `m2 d > 0`, raw `Y^2 = (f + e)^2` is strictly biased upward above `f^2`. -/
theorem naive_sq_strictly_biased (d : Dist) (f : Int)
    (hm1 : m1 d = 0) (hm2 : 0 < m2 d) :
    totalWeight d * (f * f) < expSum d (fun e => (f + e) * (f + e)) := by
  rw [expSum_sq_shift, hm1]
  omega

/-- Exact zero-bias theorem for Wick degree 2: `E[(f + e)^2 - sigma^2] = f^2`. -/
theorem wick2_unbiased (d : Dist) (f s2 : Int)
    (hm1 : m1 d = 0) (hm2 : m2 d = totalWeight d * s2) :
    expSum d (fun e => wick2 s2 (f + e)) = totalWeight d * (f * f) := by
  unfold wick2
  rw [expSum_sub, expSum_sq_shift, expSum_const, hm1, hm2]
  omega

/-- Exact zero-bias theorem for Wick degree 3: `E[(f+e)^3 - 3*s2*(f+e) - k3] = f^3`. -/
theorem wick3_unbiased (d : Dist) (f s2 k3 : Int)
    (hm1 : m1 d = 0) (hm2 : m2 d = totalWeight d * s2) (hm3 : m3 d = totalWeight d * k3) :
    expSum d (fun e => wick3 s2 k3 (f + e)) = totalWeight d * (f * f * f) := by
  have hfun : (fun e => wick3 s2 k3 (f + e)) =
      (fun e => f * f * f + 3 * (f * f - s2) * e + 3 * f * (e * e - s2) + (e * e * e - k3)) := by
    funext e; unfold wick3; grind
  rw [hfun, expSum_add, expSum_add, expSum_add, expSum_const,
      expSum_mul_left, expSum_mul_left, expSum_sub, expSum_sub, expSum_const, expSum_const]
  change totalWeight d * (f * f * f) + 3 * (f * f - s2) * m1 d +
      3 * f * (m2 d - totalWeight d * s2) + (m3 d - totalWeight d * k3) =
      totalWeight d * (f * f * f)
  rw [hm1, hm2, hm3]
  omega

/-- Exact zero-bias theorem for Wick degree 4 (general finite-moment noise;
    Gaussian specialization is `m4v = 3*s2^2, k3 = 0`). -/
theorem wick4_unbiased (d : Dist) (f s2 k3 m4v : Int)
    (hm1 : m1 d = 0)
    (hm2 : m2 d = totalWeight d * s2)
    (hm3 : m3 d = totalWeight d * k3)
    (hm4 : m4 d = totalWeight d * m4v) :
    expSum d (fun e => wick4 s2 k3 m4v (f + e)) = totalWeight d * (f * f * f * f) := by
  have hfun : (fun e => wick4 s2 k3 m4v (f + e)) =
      (fun e =>
        f * f * f * f
        + (4 * (f * f * f) - 12 * s2 * f - 4 * k3) * e
        + (6 * (f * f) - 6 * s2) * (e * e - s2)
        + 4 * f * (e * e * e - k3)
        + (e * e * e * e - m4v)) := by
    funext e; unfold wick4; grind
  rw [hfun, expSum_add, expSum_add, expSum_add, expSum_add, expSum_const,
      expSum_mul_left, expSum_mul_left, expSum_mul_left,
      expSum_sub, expSum_sub, expSum_sub, expSum_const, expSum_const, expSum_const]
  change totalWeight d * (f * f * f * f)
      + (4 * (f * f * f) - 12 * s2 * f - 4 * k3) * m1 d
      + (6 * (f * f) - 6 * s2) * (m2 d - totalWeight d * s2)
      + 4 * f * (m3 d - totalWeight d * k3)
      + (m4 d - totalWeight d * m4v)
      = totalWeight d * (f * f * f * f)
  rw [hm1, hm2, hm3, hm4]
  omega

/-! ### Theorem 1B: Distribution-Free Cross-Split U-Statistic Unbiasedness (Unknown Variance) -/

def prodExpSum (d1 d2 : Dist) (g : Int → Int → Int) : Int :=
  expSum d1 (fun e1 => expSum d2 (fun e2 => g e1 e2))

/-- For ANY two independent zero-mean noise distributions `d1`, `d2` (even with completely
    unknown and unequal variances), the cross-product `(f1 + e1)*(f2 + e2)` is exactly unbiased. -/
theorem cross_split_unbiased (d1 d2 : Dist) (f1 f2 : Int)
    (hm1 : m1 d1 = 0) (hm2 : m1 d2 = 0) :
    prodExpSum d1 d2 (fun e1 e2 => (f1 + e1) * (f2 + e2)) =
      totalWeight d1 * totalWeight d2 * (f1 * f2) := by
  unfold prodExpSum
  have hinner : ∀ e1 : Int,
      expSum d2 (fun e2 => (f1 + e1) * (f2 + e2)) = totalWeight d2 * f2 * (f1 + e1) := by
    intro e1
    rw [expSum_mul_left]
    have h1 : expSum d2 (fun e2 => f2 + e2) = totalWeight d2 * f2 := wick1_unbiased d2 f2 hm2
    rw [h1]
    grind
  have hfun : (fun e1 => expSum d2 (fun e2 => (f1 + e1) * (f2 + e2))) =
      (fun e1 => totalWeight d2 * f2 * (f1 + e1)) := funext hinner
  rw [hfun, expSum_mul_left]
  have hw : expSum d1 (fun e1 => f1 + e1) = totalWeight d1 * f1 := wick1_unbiased d1 f1 hm1
  rw [hw]
  grind

/-! ### Theorem 1C: Nonlinear Weak-Form Stabilizer Unbiasedness & Scalar Residual-Variance Decomposition -/

inductive WickDeg where
  | d0 | d1 | d2 | d3 | d4

def evalSignalPow : WickDeg → Int → Int
  | .d0, _ => 1
  | .d1, f => f
  | .d2, f => f * f
  | .d3, f => f * f * f
  | .d4, f => f * f * f * f

def evalWickDeg (s2 k3 m4v : Int) : WickDeg → Int → Int
  | .d0, y => wick0 y
  | .d1, y => wick1 y
  | .d2, y => wick2 s2 y
  | .d3, y => wick3 s2 k3 y
  | .d4, y => wick4 s2 k3 m4v y

theorem evalWickDeg_unbiased (deg : WickDeg) (d : Dist) (f s2 k3 m4v : Int)
    (hm1 : m1 d = 0)
    (hm2 : m2 d = totalWeight d * s2)
    (hm3 : m3 d = totalWeight d * k3)
    (hm4 : m4 d = totalWeight d * m4v) :
    expSum d (fun e => evalWickDeg s2 k3 m4v deg (f + e)) =
      totalWeight d * evalSignalPow deg f := by
  cases deg with
  | d0 => exact wick0_unbiased d f
  | d1 => exact wick1_unbiased d f hm1
  | d2 => exact wick2_unbiased d f s2 hm1 hm2
  | d3 => exact wick3_unbiased d f s2 k3 hm1 hm2 hm3
  | d4 => exact wick4_unbiased d f s2 k3 m4v hm1 hm2 hm3 hm4

structure WeakFormTerm where
  weight : Int
  deg : WickDeg
  signal : Int

def trueWeakSyndrome : List WeakFormTerm → Int
  | [] => 0
  | t :: rest => t.weight * evalSignalPow t.deg t.signal + trueWeakSyndrome rest

def expectedWickSyndrome (d : Dist) (s2 k3 m4v : Int) : List WeakFormTerm → Int
  | [] => 0
  | t :: rest =>
      t.weight * expSum d (fun e => evalWickDeg s2 k3 m4v t.deg (t.signal + e)) +
      expectedWickSyndrome d s2 k3 m4v rest

/-- If the true nonlinear differential stabilizer vanishes (`trueWeakSyndrome terms = 0`),
    then the expected Wick-renormalized weak-form syndrome is identically ZERO. -/
theorem wick_syndrome_unbiased (terms : List WeakFormTerm)
    (d : Dist) (s2 k3 m4v : Int)
    (hm1 : m1 d = 0)
    (hm2 : m2 d = totalWeight d * s2)
    (hm3 : m3 d = totalWeight d * k3)
    (hm4 : m4 d = totalWeight d * m4v) :
    expectedWickSyndrome d s2 k3 m4v terms = totalWeight d * trueWeakSyndrome terms := by
  induction terms with
  | nil => simp [expectedWickSyndrome, trueWeakSyndrome]
  | cons t rest ih =>
    simp only [expectedWickSyndrome, trueWeakSyndrome, ih]
    rw [evalWickDeg_unbiased t.deg d t.signal s2 k3 m4v hm1 hm2 hm3 hm4]
    grind

theorem wick_stabilizer_vanishes (terms : List WeakFormTerm)
    (d : Dist) (s2 k3 m4v : Int)
    (hm1 : m1 d = 0)
    (hm2 : m2 d = totalWeight d * s2)
    (hm3 : m3 d = totalWeight d * k3)
    (hm4 : m4 d = totalWeight d * m4v)
    (htrue : trueWeakSyndrome terms = 0) :
    expectedWickSyndrome d s2 k3 m4v terms = 0 := by
  rw [wick_syndrome_unbiased terms d s2 k3 m4v hm1 hm2 hm3 hm4, htrue]
  simp

/-- Scalar second-moment decomposition (NOT matrix whitening, generalized eigenvalues,
    or rank-3 PSD covariance): for any zero-mean noise fluctuation `eta` and any
    deterministic residual `r`, `E[(r + eta)^2] = r^2 + E[eta^2] >= E[eta^2]`, with
    strict inequality whenever `r != 0` and `totalWeight d > 0`. -/
theorem whitened_gram_decompose (d : Dist) (r : Int) (eta : Int → Int)
    (hzero : expSum d eta = 0) :
    expSum d (fun e => (r + eta e) * (r + eta e)) =
      totalWeight d * (r * r) + expSum d (fun e => eta e * eta e) := by
  have hfun : (fun e => (r + eta e) * (r + eta e)) =
      (fun e => r * r + 2 * r * eta e + eta e * eta e) := by
    funext e; grind
  rw [hfun, expSum_add, expSum_add, expSum_const, expSum_mul_left, hzero]
  omega

theorem whitened_gram_strict_min (d : Dist) (r : Int) (eta : Int → Int)
    (hW : 0 < totalWeight d) (hzero : expSum d eta = 0) (hr : r ≠ 0) :
    expSum d (fun e => eta e * eta e) < expSum d (fun e => (r + eta e) * (r + eta e)) := by
  rw [whitened_gram_decompose d r eta hzero]
  have hrr : 0 < r * r := by
    by_cases hpos : 0 < r
    · exact Int.mul_pos hpos hpos
    · have hpos' : 0 < -r := by omega
      have hsq : (-r) * (-r) = r * r := Int.neg_mul_neg r r
      rw [← hsq]
      exact Int.mul_pos hpos' hpos'
  have hprod : 0 < totalWeight d * (r * r) := Int.mul_pos hW hrr
  omega

/-!
## Part II: Fault-Tolerant Adaptive Discovery Threshold Theorem

Exact nonnegative rational arithmetic (`NNQ`, zero custom axioms) + universal
structural induction over arbitrary finite-horizon adaptive experiment policies
(`AdaptivePolicy` / `BranchList`), proving:
  1. Discrete Optional Stopping Theorem for adaptive e-processes (`E[E_tau] <= E_0`)
  2. Exact Anytime-Valid Ville's Inequality (`P(exists t: E_t >= thresh) <= E_0 / thresh`)
  3. Recursive Chain Union Bound (`P(any false step in depth D) <= D * step_alpha`)
  4. Chain union bound under an assumed per-step geometric bound (`stepErrs[i] <= r^m`
     and `D * r^m <= alpha` are hypotheses; Chernoff decay and `m = O(log(D / alpha))`
     are not formalized here).
-/

structure NNQ where
  num : Nat
  den : Nat
  den_pos : 0 < den

namespace NNQ

def zero : NNQ := ⟨0, 1, Nat.zero_lt_one⟩
def one : NNQ := ⟨1, 1, Nat.zero_lt_one⟩

def add (a b : NNQ) : NNQ :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : NNQ) : NNQ :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def pow (a : NNQ) : Nat → NNQ
  | 0 => one
  | n + 1 => mul a (pow a n)

def le (a b : NNQ) : Prop := a.num * b.den ≤ b.num * a.den

instance : LE NNQ := ⟨NNQ.le⟩
instance : DecidableRel (fun a b : NNQ => a ≤ b) :=
  fun a b => inferInstanceAs (Decidable (a.num * b.den ≤ b.num * a.den))

def sumList : List NNQ → NNQ
  | [] => zero
  | x :: xs => add x (sumList xs)

theorem nnq_le_refl (a : NNQ) : a ≤ a := Nat.le_refl _

theorem nnq_le_trans {a b c : NNQ} (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c := by
  change a.num * b.den ≤ b.num * a.den at hab
  change b.num * c.den ≤ c.num * b.den at hbc
  change a.num * c.den ≤ c.num * a.den
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    Nat.mul_le_mul_right c.den hab
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    Nat.mul_le_mul_right a.den hbc
  have hcomb : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
    have hl : (a.num * c.den) * b.den = a.num * b.den * c.den := by grind
    have hm : b.num * a.den * c.den = b.num * c.den * a.den := by grind
    have hr : c.num * b.den * a.den = (c.num * a.den) * b.den := by grind
    omega
  exact Nat.le_of_mul_le_mul_right hcomb b.den_pos

theorem nnq_zero_le (a : NNQ) : zero ≤ a := by
  change 0 * a.den ≤ a.num * 1
  simp

theorem nnq_mul_zero_le (a : NNQ) : mul a zero ≤ zero := by
  change (a.num * 0) * 1 ≤ 0 * (a.den * 1)
  simp

theorem nnq_mul_le_left (c : NNQ) {a b : NNQ} (hab : a ≤ b) : mul c a ≤ mul c b := by
  change a.num * b.den ≤ b.num * a.den at hab
  change (c.num * a.num) * (c.den * b.den) ≤ (c.num * b.num) * (c.den * a.den)
  have h1 := Nat.mul_le_mul_left (c.num * c.den) hab
  have hl : (c.num * a.num) * (c.den * b.den) = (c.num * c.den) * (a.num * b.den) := by grind
  have hr : (c.num * b.num) * (c.den * a.den) = (c.num * c.den) * (b.num * a.den) := by grind
  omega

theorem nnq_mul_le_right (c : NNQ) {a b : NNQ} (hab : a ≤ b) : mul a c ≤ mul b c := by
  change a.num * b.den ≤ b.num * a.den at hab
  change (a.num * c.num) * (b.den * c.den) ≤ (b.num * c.num) * (a.den * c.den)
  have h1 := Nat.mul_le_mul_left (c.num * c.den) hab
  have hl : (a.num * c.num) * (b.den * c.den) = (c.num * c.den) * (a.num * b.den) := by grind
  have hr : (b.num * c.num) * (a.den * c.den) = (c.num * c.den) * (b.num * a.den) := by grind
  omega

theorem nnq_mul_one_le (a : NNQ) : mul a one ≤ a := by
  change (a.num * 1) * a.den ≤ a.num * (a.den * 1)
  simp

theorem nnq_one_mul_le (a : NNQ) : mul one a ≤ a := by
  change (1 * a.num) * a.den ≤ a.num * (1 * a.den)
  simp

theorem nnq_mul_comm_le (a b : NNQ) : mul a b ≤ mul b a := by
  change (a.num * b.num) * (b.den * a.den) ≤ (b.num * a.num) * (a.den * b.den)
  have h : (a.num * b.num) * (b.den * a.den) = (b.num * a.num) * (a.den * b.den) := by grind
  omega

theorem nnq_mul_assoc_le (a b c : NNQ) : mul (mul a b) c ≤ mul a (mul b c) := by
  change ((a.num * b.num) * c.num) * (a.den * (b.den * c.den)) ≤
      (a.num * (b.num * c.num)) * ((a.den * b.den) * c.den)
  have h : ((a.num * b.num) * c.num) * (a.den * (b.den * c.den)) =
      (a.num * (b.num * c.num)) * ((a.den * b.den) * c.den) := by grind
  omega

theorem nnq_mul_left_comm_le (a b c : NNQ) : mul a (mul b c) ≤ mul b (mul a c) := by
  have h1 := nnq_mul_comm_le a (mul b c)
  have h2 := nnq_mul_assoc_le b c a
  have h3 := nnq_mul_le_left b (nnq_mul_comm_le c a)
  exact nnq_le_trans h1 (nnq_le_trans h2 h3)

theorem nnq_add_le_add {a b c d : NNQ} (hab : a ≤ b) (hcd : c ≤ d) : add a c ≤ add b d := by
  change a.num * b.den ≤ b.num * a.den at hab
  change c.num * d.den ≤ d.num * c.den at hcd
  change (a.num * c.den + c.num * a.den) * (b.den * d.den) ≤
      (b.num * d.den + d.num * b.den) * (a.den * c.den)
  have h1 := Nat.mul_le_mul_left (c.den * d.den) hab
  have h2 := Nat.mul_le_mul_left (a.den * b.den) hcd
  have p1 : (a.num * c.den) * (b.den * d.den) = (c.den * d.den) * (a.num * b.den) := by grind
  have p2 : (b.num * d.den) * (a.den * c.den) = (c.den * d.den) * (b.num * a.den) := by grind
  have p3 : (c.num * a.den) * (b.den * d.den) = (a.den * b.den) * (c.num * d.den) := by grind
  have p4 : (d.num * b.den) * (a.den * c.den) = (a.den * b.den) * (d.num * c.den) := by grind
  rw [Nat.add_mul, Nat.add_mul]
  omega

theorem nnq_mul_add_le (c a b : NNQ) : mul c (add a b) ≤ add (mul c a) (mul c b) := by
  change (c.num * (a.num * b.den + b.num * a.den)) * ((c.den * a.den) * (c.den * b.den)) ≤
      ((c.num * a.num) * (c.den * b.den) + (c.num * b.num) * (c.den * a.den)) *
      (c.den * (a.den * b.den))
  have h : (c.num * (a.num * b.den + b.num * a.den)) * ((c.den * a.den) * (c.den * b.den)) =
      ((c.num * a.num) * (c.den * b.den) + (c.num * b.num) * (c.den * a.den)) *
      (c.den * (a.den * b.den)) := by grind
  omega

theorem nnq_add_mul_le (c a b : NNQ) : add (mul c a) (mul c b) ≤ mul c (add a b) := by
  change ((c.num * a.num) * (c.den * b.den) + (c.num * b.num) * (c.den * a.den)) *
      (c.den * (a.den * b.den)) ≤
      (c.num * (a.num * b.den + b.num * a.den)) * ((c.den * a.den) * (c.den * b.den))
  have h : ((c.num * a.num) * (c.den * b.den) + (c.num * b.num) * (c.den * a.den)) *
      (c.den * (a.den * b.den)) =
      (c.num * (a.num * b.den + b.num * a.den)) * ((c.den * a.den) * (c.den * b.den)) := by grind
  omega

theorem nnq_sumList_le {xs ys : List NNQ}
    (hlen : xs.length = ys.length)
    (hpoint : ∀ i (hi : i < xs.length), xs[i] ≤ ys[i]'(hlen ▸ hi)) :
    sumList xs ≤ sumList ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => exact nnq_le_refl _
    | cons _ _ => simp at hlen
  | cons x rx ih =>
    cases ys with
    | nil => simp at hlen
    | cons y ry =>
      simp only [sumList]
      have hhead : x ≤ y := hpoint 0 (by simp)
      have hlen' : rx.length = ry.length := by simpa using hlen
      have htail : sumList rx ≤ sumList ry := ih hlen' (fun i hi => by
        have hp := hpoint (i + 1) (Nat.succ_lt_succ hi)
        simpa using hp)
      exact nnq_add_le_add hhead htail

theorem nnq_pow_antitone (r : NNQ) (hr : r ≤ one) :
    ∀ m n : Nat, m ≤ n → pow r n ≤ pow r m := by
  intro m n hmn
  induction hmn with
  | refl => exact nnq_le_refl _
  | @step k _ ih =>
    have hstep : mul r (pow r k) ≤ pow r k :=
      nnq_le_trans (nnq_mul_le_right (pow r k) hr) (nnq_one_mul_le (pow r k))
    exact nnq_le_trans hstep ih

end NNQ

/-! ### Mutual-Inductive Adapted Experiment Policy Tree & Optional Stopping / Ville's Inequality -/

mutual
/-- An adaptive sequential experiment policy of arbitrary depth:
    either stop immediately or choose an adaptive experiment whose outcomes
    carry `(prob, eVal, nextPolicy)`. -/
inductive AdaptivePolicy where
  | stop : AdaptivePolicy
  | query : BranchList → AdaptivePolicy

inductive BranchList where
  | nil : BranchList
  | cons : NNQ → NNQ → AdaptivePolicy → BranchList → BranchList
end

def branchEMass : BranchList → NNQ
  | .nil => NNQ.zero
  | .cons p e _ rest => NNQ.add (NNQ.mul p e) (branchEMass rest)

mutual
/-- Validity of an adaptive e-process under H0: at every adaptive query node,
    `E_{H0}[e_t | F_{t-1}] = sum_i prob_i * eVal_i <= 1`. -/
def ValidEProcess : AdaptivePolicy → Prop
  | .stop => True
  | .query bs => branchEMass bs ≤ NNQ.one ∧ ValidBranches bs

def ValidBranches : BranchList → Prop
  | .nil => True
  | .cons _ _ child rest => ValidEProcess child ∧ ValidBranches rest
end

mutual
def expectedWealth : AdaptivePolicy → NNQ → NNQ
  | .stop, w => w
  | .query bs, w => expectedWealthBranches bs w

def expectedWealthBranches : BranchList → NNQ → NNQ
  | .nil, _ => NNQ.zero
  | .cons p e child rest, w =>
      NNQ.add (NNQ.mul p (expectedWealth child (NNQ.mul w e)))
              (expectedWealthBranches rest w)
end

mutual
def crossingProb (thresh : NNQ) : AdaptivePolicy → NNQ → NNQ
  | .stop, w => if thresh ≤ w then NNQ.one else NNQ.zero
  | .query bs, w => if thresh ≤ w then NNQ.one else crossingProbBranches thresh bs w

def crossingProbBranches (thresh : NNQ) : BranchList → NNQ → NNQ
  | .nil, _ => NNQ.zero
  | .cons p e child rest, w =>
      NNQ.add (NNQ.mul p (crossingProb thresh child (NNQ.mul w e)))
              (crossingProbBranches thresh rest w)
end

mutual
def stopOnCross (thresh : NNQ) : AdaptivePolicy → NNQ → AdaptivePolicy
  | .stop, _ => .stop
  | .query bs, w => if thresh ≤ w then .stop else .query (stopOnCrossBranches thresh bs w)

def stopOnCrossBranches (thresh : NNQ) : BranchList → NNQ → BranchList
  | .nil, _ => .nil
  | .cons p e child rest, w =>
      .cons p e (stopOnCross thresh child (NNQ.mul w e)) (stopOnCrossBranches thresh rest w)
end

theorem branchEMass_stopOnCross (thresh : NNQ) (bs : BranchList) (w : NNQ) :
    branchEMass (stopOnCrossBranches thresh bs w) = branchEMass bs := by
  cases bs with
  | nil => rfl
  | cons p e child rest =>
    simp only [stopOnCrossBranches, branchEMass]
    rw [branchEMass_stopOnCross thresh rest w]

/-! ### Theorem 2A: Discrete Optional Stopping Theorem for Adaptive E-Processes -/

mutual
theorem adaptive_opt_stopping (t : AdaptivePolicy) (hvalid : ValidEProcess t) (w : NNQ) :
    expectedWealth t w ≤ w := by
  cases t with
  | stop => exact NNQ.nnq_le_refl w
  | query bs =>
    rcases hvalid with ⟨hcond, hsub⟩
    simp only [expectedWealth]
    have h1 := adaptive_opt_stopping_branches bs hsub w
    exact NNQ.nnq_le_trans h1
      (NNQ.nnq_le_trans (NNQ.nnq_mul_le_left w hcond) (NNQ.nnq_mul_one_le w))

theorem adaptive_opt_stopping_branches (bs : BranchList) (hvalid : ValidBranches bs) (w : NNQ) :
    expectedWealthBranches bs w ≤ NNQ.mul w (branchEMass bs) := by
  cases bs with
  | nil =>
    simp only [expectedWealthBranches, branchEMass]
    exact NNQ.nnq_zero_le _
  | cons p e child rest =>
    rcases hvalid with ⟨hchild, hrest⟩
    simp only [expectedWealthBranches, branchEMass]
    have hc : expectedWealth child (NNQ.mul w e) ≤ NNQ.mul w e :=
      adaptive_opt_stopping child hchild (NNQ.mul w e)
    have hhead1 : NNQ.mul p (expectedWealth child (NNQ.mul w e)) ≤ NNQ.mul p (NNQ.mul w e) :=
      NNQ.nnq_mul_le_left p hc
    have hhead2 : NNQ.mul p (NNQ.mul w e) ≤ NNQ.mul w (NNQ.mul p e) :=
      NNQ.nnq_mul_left_comm_le p w e
    have hhead := NNQ.nnq_le_trans hhead1 hhead2
    have htail := adaptive_opt_stopping_branches rest hrest w
    exact NNQ.nnq_le_trans (NNQ.nnq_add_le_add hhead htail)
      (NNQ.nnq_add_mul_le w (NNQ.mul p e) (branchEMass rest))
end

mutual
theorem stopOnCross_valid (thresh : NNQ) (t : AdaptivePolicy)
    (hvalid : ValidEProcess t) (w : NNQ) :
    ValidEProcess (stopOnCross thresh t w) := by
  cases t with
  | stop => trivial
  | query bs =>
    rcases hvalid with ⟨hcond, hsub⟩
    unfold stopOnCross
    split
    · trivial
    · refine ⟨?_, stopOnCross_branches_valid thresh bs hsub w⟩
      rw [branchEMass_stopOnCross]
      exact hcond

theorem stopOnCross_branches_valid (thresh : NNQ) (bs : BranchList)
    (hvalid : ValidBranches bs) (w : NNQ) :
    ValidBranches (stopOnCrossBranches thresh bs w) := by
  cases bs with
  | nil => trivial
  | cons p e child rest =>
    rcases hvalid with ⟨hchild, hrest⟩
    exact ⟨stopOnCross_valid thresh child hchild (NNQ.mul w e),
           stopOnCross_branches_valid thresh rest hrest w⟩
end

mutual
theorem thresh_cross_le_wealth (thresh : NNQ) (t : AdaptivePolicy) (w : NNQ) :
    NNQ.mul thresh (crossingProb thresh t w) ≤ expectedWealth (stopOnCross thresh t w) w := by
  cases t with
  | stop =>
    simp only [crossingProb, stopOnCross, expectedWealth]
    split
    · rename_i hge
      exact NNQ.nnq_le_trans (NNQ.nnq_mul_one_le thresh) hge
    · exact NNQ.nnq_le_trans (NNQ.nnq_mul_zero_le thresh) (NNQ.nnq_zero_le w)
  | query bs =>
    simp only [crossingProb, stopOnCross]
    split
    · rename_i hge
      simp only [expectedWealth]
      exact NNQ.nnq_le_trans (NNQ.nnq_mul_one_le thresh) hge
    · simp only [expectedWealth]
      exact thresh_cross_branches_le_wealth thresh bs w

theorem thresh_cross_branches_le_wealth
    (thresh : NNQ) (bs : BranchList) (w : NNQ) :
    NNQ.mul thresh (crossingProbBranches thresh bs w) ≤
      expectedWealthBranches (stopOnCrossBranches thresh bs w) w := by
  cases bs with
  | nil =>
    simp only [crossingProbBranches, stopOnCrossBranches, expectedWealthBranches]
    exact NNQ.nnq_mul_zero_le thresh
  | cons p e child rest =>
    simp only [crossingProbBranches, stopOnCrossBranches, expectedWealthBranches]
    have hdist := NNQ.nnq_mul_add_le thresh
      (NNQ.mul p (crossingProb thresh child (NNQ.mul w e)))
      (crossingProbBranches thresh rest w)
    have hchild := thresh_cross_le_wealth thresh child (NNQ.mul w e)
    have hhead : NNQ.mul thresh (NNQ.mul p (crossingProb thresh child (NNQ.mul w e))) ≤
        NNQ.mul p (expectedWealth (stopOnCross thresh child (NNQ.mul w e)) (NNQ.mul w e)) :=
      NNQ.nnq_le_trans (NNQ.nnq_mul_left_comm_le thresh p _) (NNQ.nnq_mul_le_left p hchild)
    have htail := thresh_cross_branches_le_wealth thresh rest w
    exact NNQ.nnq_le_trans hdist (NNQ.nnq_add_le_add hhead htail)
end

/-- Theorem 2B (Exact Anytime-Valid Ville's Inequality for Adaptive Discovery):
    Starting from unit wealth `E_0 = 1`, for ANY valid adaptive experimentation policy `t`
    and ANY rejection threshold `thresh` (e.g. `1/alpha`),
    `thresh * P_{H0}(exists step: E_t >= thresh) <= 1`. -/
theorem adaptive_ville_ineq (thresh : NNQ) (t : AdaptivePolicy)
    (hvalid : ValidEProcess t) :
    NNQ.mul thresh (crossingProb thresh t NNQ.one) ≤ NNQ.one := by
  have h1 := thresh_cross_le_wealth thresh t NNQ.one
  have h2 := adaptive_opt_stopping (stopOnCross thresh t NNQ.one)
    (stopOnCross_valid thresh t hvalid NNQ.one) NNQ.one
  exact NNQ.nnq_le_trans h1 h2

/-! ### Theorem 2C: Fault-Tolerant Recursive Discovery Threshold Theorem (Depth D) -/

def repeatSum (n : Nat) (x : NNQ) : NNQ :=
  NNQ.sumList (List.replicate n x)

def natScale (n : Nat) (x : NNQ) : NNQ :=
  ⟨n * x.num, x.den, x.den_pos⟩

theorem repeatSum_le_natScale (n : Nat) (x : NNQ) : repeatSum n x ≤ natScale n x := by
  induction n with
  | zero =>
    change NNQ.zero ≤ ⟨0 * x.num, x.den, x.den_pos⟩
    exact NNQ.nnq_zero_le _
  | succ k ih =>
    simp only [repeatSum, List.replicate_succ, NNQ.sumList]
    have hstep := NNQ.nnq_add_le_add (NNQ.nnq_le_refl x) ih
    have hcomb : NNQ.add x (natScale k x) ≤ natScale (k + 1) x := by
      change (x.num * x.den + (k * x.num) * x.den) * x.den ≤
          ((k + 1) * x.num) * (x.den * x.den)
      have h : (x.num * x.den + (k * x.num) * x.den) * x.den =
          ((k + 1) * x.num) * (x.den * x.den) := by grind
      omega
    exact NNQ.nnq_le_trans hstep hcomb

/-- Recursive Chain Union Bound: if each step in a depth-D recursive discovery chain
    has false-promotion probability `<= stepErr`, then the cumulative failure
    probability across the entire chain is `<= D * stepErr`. -/
theorem recursive_chain_union (D : Nat) (stepErr : NNQ) (stepErrs : List NNQ)
    (hlen : stepErrs.length = D)
    (hbound : ∀ i (hi : i < stepErrs.length), stepErrs[i] ≤ stepErr) :
    NNQ.sumList stepErrs ≤ natScale D stepErr := by
  have h1 : NNQ.sumList stepErrs ≤ repeatSum D stepErr := by
    unfold repeatSum
    apply NNQ.nnq_sumList_le (by simp [hlen])
    intro i hi
    simpa using hbound i hi
  exact NNQ.nnq_le_trans h1 (repeatSum_le_natScale D stepErr)

/-- Chain union-bound corollary: assuming each step of a depth-`D` chain has
    error bounded by `r^m` (`stepErrs[i] <= r^m`) and `D * r^m <= alpha`, cumulative
    error across the depth-`D` chain is bounded by `alpha`. Does not derive Chernoff
    decay or `m = O(log(D / alpha))`. -/
theorem ft_threshold_suppression
    (D m : Nat) (r alpha : NNQ) (stepErrs : List NNQ)
    (hlen : stepErrs.length = D)
    (hperStep : ∀ i (hi : i < stepErrs.length), stepErrs[i] ≤ NNQ.pow r m)
    (hthresh : natScale D (NNQ.pow r m) ≤ alpha) :
    NNQ.sumList stepErrs ≤ alpha := by
  exact NNQ.nnq_le_trans (recursive_chain_union D (NNQ.pow r m) stepErrs hlen hperStep) hthresh

/-- Monotonicity of `D * r^m` in `m`: adding more rounds `m <= m'`
    preserves `D * r^m <= alpha` whenever `r <= 1`. -/
theorem more_rounds_preserves_threshold
    (D m m' : Nat) (r alpha : NNQ)
    (hr : r ≤ NNQ.one) (hm : m ≤ m')
    (hthresh : natScale D (NNQ.pow r m) ≤ alpha) :
    natScale D (NNQ.pow r m') ≤ alpha := by
  have hpow : NNQ.pow r m' ≤ NNQ.pow r m := NNQ.nnq_pow_antitone r hr m m' hm
  have hscale : natScale D (NNQ.pow r m') ≤ natScale D (NNQ.pow r m) := by
    change (D * (NNQ.pow r m').num) * (NNQ.pow r m).den ≤
        (D * (NNQ.pow r m).num) * (NNQ.pow r m').den
    change (NNQ.pow r m').num * (NNQ.pow r m).den ≤
        (NNQ.pow r m).num * (NNQ.pow r m').den at hpow
    rw [Nat.mul_assoc, Nat.mul_assoc]
    exact Nat.mul_le_mul_left D hpow
  exact NNQ.nnq_le_trans hscale hthresh

end ApedpChecked.Wick
