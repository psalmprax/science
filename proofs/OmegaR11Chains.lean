import Lean
namespace OmegaR11
def power {A : Type} (mul : A → A → A) (one x : A) : Nat → A
  | 0 => one
  | n+1 => mul (power mul one x n) x

theorem power_add {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (right : ∀ a, mul a one = a) (m n : Nat) :
    mul (power mul one x m) (power mul one x n) = power mul one x (m+n) := by
  induction n with
  | zero => simp [power, right]
  | succ n ih =>
    simp only [power]
    rw [← assoc, ih]
    rfl

theorem combine {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (right : ∀ a, mul a one = a)
    {a b : A} {m n : Nat} (ha : a = power mul one x m)
    (hb : b = power mul one x n) :
    mul a b = power mul one x (m+n) := by
  rw [ha, hb, power_add mul one x assoc right]


theorem chain_45 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v3
     let v7 := mul v6 v5
     v7) = power mul one x 45 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v3
  let v7 := mul v6 v5
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 25 := combine mul one x assoc right h5 h3
  have h7 : v7 = power mul one x 45 := combine mul one x assoc right h6 h5
  exact h7

theorem chain_24 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     v5) = power mul one x 24 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  exact h5

theorem chain_129 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     v8) = power mul one x 129 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 64 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 128 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 129 := combine mul one x assoc right h7 h0
  exact h8

theorem chain_216 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v9
     v10) = power mul one x 216 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v9
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 13 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 26 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 27 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 54 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 108 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 216 := combine mul one x assoc right h9 h9
  exact h10

theorem chain_90 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     v9) = power mul one x 90 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 44 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 45 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 90 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_206 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     let v11 := mul v10 v10
     v11) = power mul one x 206 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  let v11 := mul v10 v10
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 25 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 50 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 51 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 102 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 103 := combine mul one x assoc right h9 h0
  have h11 : v11 = power mul one x 206 := combine mul one x assoc right h10 h10
  exact h11

theorem chain_198 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     v10) = power mul one x 198 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 48 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 49 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 98 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 99 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 198 := combine mul one x assoc right h9 h9
  exact h10

theorem chain_131 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     v9) = power mul one x 131 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 64 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 65 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 130 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 131 := combine mul one x assoc right h8 h0
  exact h9

theorem chain_145 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     v9) = power mul one x 145 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 36 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 72 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 144 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 145 := combine mul one x assoc right h8 h0
  exact h9

theorem chain_173 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 173 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 21 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 42 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 43 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 86 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 172 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 173 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_132 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     v8) = power mul one x 132 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 33 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 66 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 132 := combine mul one x assoc right h7 h7
  exact h8

theorem chain_81 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     v8) = power mul one x 81 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 40 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 80 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 81 := combine mul one x assoc right h7 h0
  exact h8

theorem chain_93 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v3
     let v7 := mul v6 v6
     let v8 := mul v7 v6
     let v9 := mul v8 v2
     v9) = power mul one x 93 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v3
  let v7 := mul v6 v6
  let v8 := mul v7 v6
  let v9 := mul v8 v2
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 30 := combine mul one x assoc right h5 h3
  have h7 : v7 = power mul one x 60 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 90 := combine mul one x assoc right h7 h6
  have h9 : v9 = power mul one x 93 := combine mul one x assoc right h8 h2
  exact h9

theorem chain_126 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v2
     let v5 := mul v4 v3
     let v6 := mul v5 v5
     let v7 := mul v6 v2
     let v8 := mul v7 v6
     let v9 := mul v8 v8
     v9) = power mul one x 126 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v2
  let v5 := mul v4 v3
  let v6 := mul v5 v5
  let v7 := mul v6 v2
  let v8 := mul v7 v6
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h2
  have h5 : v5 = power mul one x 15 := combine mul one x assoc right h4 h3
  have h6 : v6 = power mul one x 30 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 33 := combine mul one x assoc right h6 h2
  have h8 : v8 = power mul one x 63 := combine mul one x assoc right h7 h6
  have h9 : v9 = power mul one x 126 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_88 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     v8) = power mul one x 88 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 44 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 88 := combine mul one x assoc right h7 h7
  exact h8

theorem chain_83 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     v9) = power mul one x 83 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 40 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 41 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 82 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 83 := combine mul one x assoc right h8 h0
  exact h9

theorem chain_41 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     v7) = power mul one x 41 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 40 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 41 := combine mul one x assoc right h6 h0
  exact h7

theorem chain_182 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     let v11 := mul v10 v10
     v11) = power mul one x 182 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  let v11 := mul v10 v10
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 44 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 45 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 90 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 91 := combine mul one x assoc right h9 h0
  have h11 : v11 = power mul one x 182 := combine mul one x assoc right h10 h10
  exact h11

theorem chain_153 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     v10) = power mul one x 153 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 19 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 38 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 76 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 152 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 153 := combine mul one x assoc right h9 h0
  exact h10

theorem chain_197 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     v10) = power mul one x 197 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 48 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 49 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 98 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 196 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 197 := combine mul one x assoc right h9 h0
  exact h10

theorem chain_180 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     let v10 := mul v9 v9
     v10) = power mul one x 180 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  let v10 := mul v9 v9
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 44 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 45 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 90 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 180 := combine mul one x assoc right h9 h9
  exact h10

theorem chain_34 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     v6) = power mul one x 34 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 17 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 34 := combine mul one x assoc right h5 h5
  exact h6

theorem chain_65 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     v7) = power mul one x 65 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 64 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 65 := combine mul one x assoc right h6 h0
  exact h7

theorem chain_184 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v9
     v10) = power mul one x 184 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v9
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 23 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 46 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 92 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 184 := combine mul one x assoc right h9 h9
  exact h10

theorem chain_211 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 211 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 13 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 26 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 52 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 104 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 105 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 210 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 211 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_162 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     v9) = power mul one x 162 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 40 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 80 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 81 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 162 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_236 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v10
     v11) = power mul one x 236 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v10
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 29 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 58 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 59 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 118 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 236 := combine mul one x assoc right h10 h10
  exact h11

theorem chain_85 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     v9) = power mul one x 85 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 21 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 42 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 84 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 85 := combine mul one x assoc right h8 h0
  exact h9

theorem chain_217 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 217 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 13 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 26 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 27 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 54 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 108 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 216 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 217 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_237 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v10
     let v12 := mul v11 v0
     v12) = power mul one x 237 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v10
  let v12 := mul v11 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 29 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 58 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 59 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 118 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 236 := combine mul one x assoc right h10 h10
  have h12 : v12 = power mul one x 237 := combine mul one x assoc right h11 h0
  exact h12

theorem chain_115 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     v10) = power mul one x 115 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 56 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 57 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 114 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 115 := combine mul one x assoc right h9 h0
  exact h10

theorem chain_151 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 151 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 36 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 37 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 74 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 75 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 150 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 151 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_238 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     let v12 := mul v11 v11
     v12) = power mul one x 238 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  let v12 := mul v11 v11
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 29 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 58 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 59 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 118 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 119 := combine mul one x assoc right h10 h0
  have h12 : v12 = power mul one x 238 := combine mul one x assoc right h11 h11
  exact h12

theorem chain_167 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 167 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 40 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 41 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 82 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 83 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 166 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 167 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_188 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v2
     let v7 := mul v6 v5
     let v8 := mul v7 v7
     let v9 := mul v8 v4
     let v10 := mul v9 v6
     v10) = power mul one x 188 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v2
  let v7 := mul v6 v5
  let v8 := mul v7 v7
  let v9 := mul v8 v4
  let v10 := mul v9 v6
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 36 := combine mul one x assoc right h5 h2
  have h7 : v7 = power mul one x 68 := combine mul one x assoc right h6 h5
  have h8 : v8 = power mul one x 136 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 152 := combine mul one x assoc right h8 h4
  have h10 : v10 = power mul one x 188 := combine mul one x assoc right h9 h6
  exact h10

theorem chain_185 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 185 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 23 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 46 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 92 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 184 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 185 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_120 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     v9) = power mul one x 120 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 15 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 30 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 60 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 120 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_135 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     v10) = power mul one x 135 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 33 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 66 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 67 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 134 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 135 := combine mul one x assoc right h9 h0
  exact h10

theorem chain_43 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     v8) = power mul one x 43 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 21 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 42 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 43 := combine mul one x assoc right h7 h0
  exact h8

theorem chain_38 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     v7) = power mul one x 38 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 19 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 38 := combine mul one x assoc right h6 h6
  exact h7

theorem chain_76 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     v8) = power mul one x 76 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 19 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 38 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 76 := combine mul one x assoc right h7 h7
  exact h8

theorem chain_60 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v1
     let v4 := mul v3 v3
     let v5 := mul v4 v3
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     v7) = power mul one x 60 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v1
  let v4 := mul v3 v3
  let v5 := mul v4 v3
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h1
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 15 := combine mul one x assoc right h4 h3
  have h6 : v6 = power mul one x 30 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 60 := combine mul one x assoc right h6 h6
  exact h7

theorem chain_235 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     let v11 := mul v10 v10
     let v12 := mul v11 v0
     v12) = power mul one x 235 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  let v11 := mul v10 v10
  let v12 := mul v11 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 29 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 58 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 116 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 117 := combine mul one x assoc right h9 h0
  have h11 : v11 = power mul one x 234 := combine mul one x assoc right h10 h10
  have h12 : v12 = power mul one x 235 := combine mul one x assoc right h11 h0
  exact h12

theorem chain_225 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     v10) = power mul one x 225 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 56 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 112 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 224 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 225 := combine mul one x assoc right h9 h0
  exact h10

theorem chain_30 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v1
     let v4 := mul v3 v2
     let v5 := mul v4 v4
     let v6 := mul v5 v4
     v6) = power mul one x 30 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v1
  let v4 := mul v3 v2
  let v5 := mul v4 v4
  let v6 := mul v5 v4
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h1
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h2
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 30 := combine mul one x assoc right h5 h4
  exact h6

theorem chain_108 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     v9) = power mul one x 108 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 13 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 26 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 27 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 54 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 108 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_179 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 179 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 44 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 88 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 89 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 178 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 179 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_42 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     v7) = power mul one x 42 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 20 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 21 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 42 := combine mul one x assoc right h6 h6
  exact h7

theorem chain_234 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     let v11 := mul v10 v10
     v11) = power mul one x 234 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  let v11 := mul v10 v10
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 29 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 58 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 116 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 117 := combine mul one x assoc right h9 h0
  have h11 : v11 = power mul one x 234 := combine mul one x assoc right h10 h10
  exact h11

theorem chain_53 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     v8) = power mul one x 53 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 13 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 26 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 52 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 53 := combine mul one x assoc right h7 h0
  exact h8

theorem chain_213 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 213 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 13 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 26 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 52 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 53 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 106 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 212 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 213 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_134 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     v9) = power mul one x 134 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 33 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 66 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 67 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 134 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_92 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     v9) = power mul one x 92 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 23 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 46 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 92 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_203 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 203 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 25 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 50 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 100 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 101 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 202 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 203 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_140 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     v9) = power mul one x 140 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 17 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 34 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 35 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 70 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 140 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_39 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v4
     let v7 := mul v6 v2
     v7) = power mul one x 39 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v4
  let v7 := mul v6 v2
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 36 := combine mul one x assoc right h5 h4
  have h7 : v7 = power mul one x 39 := combine mul one x assoc right h6 h2
  exact h7

theorem chain_191 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v4
     let v7 := mul v6 v6
     let v8 := mul v7 v1
     let v9 := mul v8 v6
     let v10 := mul v9 v7
     let v11 := mul v10 v2
     let v12 := mul v11 v3
     v12) = power mul one x 191 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v4
  let v7 := mul v6 v6
  let v8 := mul v7 v1
  let v9 := mul v8 v6
  let v10 := mul v9 v7
  let v11 := mul v10 v2
  let v12 := mul v11 v3
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 36 := combine mul one x assoc right h5 h4
  have h7 : v7 = power mul one x 72 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 74 := combine mul one x assoc right h7 h1
  have h9 : v9 = power mul one x 110 := combine mul one x assoc right h8 h6
  have h10 : v10 = power mul one x 182 := combine mul one x assoc right h9 h7
  have h11 : v11 = power mul one x 185 := combine mul one x assoc right h10 h2
  have h12 : v12 = power mul one x 191 := combine mul one x assoc right h11 h3
  exact h12

theorem chain_133 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     v9) = power mul one x 133 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 33 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 66 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 132 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 133 := combine mul one x assoc right h8 h0
  exact h9

theorem chain_221 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v1
     let v6 := mul v5 v5
     let v7 := mul v6 v5
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v8
     let v11 := mul v10 v2
     v11) = power mul one x 221 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v1
  let v6 := mul v5 v5
  let v7 := mul v6 v5
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v8
  let v11 := mul v10 v2
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h1
  have h6 : v6 = power mul one x 36 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 54 := combine mul one x assoc right h6 h5
  have h8 : v8 = power mul one x 108 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 109 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 217 := combine mul one x assoc right h9 h8
  have h11 : v11 = power mul one x 221 := combine mul one x assoc right h10 h2
  exact h11

theorem chain_148 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     v9) = power mul one x 148 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 36 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 37 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 74 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 148 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_79 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     v10) = power mul one x 79 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 19 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 38 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 39 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 78 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 79 := combine mul one x assoc right h9 h0
  exact h10

theorem chain_77 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     v9) = power mul one x 77 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 9 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 18 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 19 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 38 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 76 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 77 := combine mul one x assoc right h8 h0
  exact h9

theorem chain_200 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     v9) = power mul one x 200 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 25 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 50 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 100 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 200 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_119 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     v11) = power mul one x 119 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 29 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 58 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 59 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 118 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 119 := combine mul one x assoc right h10 h0
  exact h11

theorem chain_64 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     v6) = power mul one x 64 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 8 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 16 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 32 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 64 := combine mul one x assoc right h5 h5
  exact h6

theorem chain_47 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v1
     let v4 := mul v3 v3
     let v5 := mul v4 v3
     let v6 := mul v5 v5
     let v7 := mul v6 v5
     let v8 := mul v7 v1
     v8) = power mul one x 47 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v1
  let v4 := mul v3 v3
  let v5 := mul v4 v3
  let v6 := mul v5 v5
  let v7 := mul v6 v5
  let v8 := mul v7 v1
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h1
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 15 := combine mul one x assoc right h4 h3
  have h6 : v6 = power mul one x 30 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 45 := combine mul one x assoc right h6 h5
  have h8 : v8 = power mul one x 47 := combine mul one x assoc right h7 h1
  exact h8

theorem chain_106 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v0
     let v9 := mul v8 v8
     v9) = power mul one x 106 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v0
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 13 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 26 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 52 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 53 := combine mul one x assoc right h7 h0
  have h9 : v9 = power mul one x 106 := combine mul one x assoc right h8 h8
  exact h9

theorem chain_110 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     v10) = power mul one x 110 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 13 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 26 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 27 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 54 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 55 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 110 := combine mul one x assoc right h9 h9
  exact h10

theorem chain_201 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     let v10 := mul v9 v0
     v10) = power mul one x 201 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  let v10 := mul v9 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 25 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 50 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 100 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 200 := combine mul one x assoc right h8 h8
  have h10 : v10 = power mul one x 201 := combine mul one x assoc right h9 h0
  exact h10

theorem chain_239 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v0
     let v5 := mul v4 v4
     let v6 := mul v5 v5
     let v7 := mul v6 v0
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     let v10 := mul v9 v9
     let v11 := mul v10 v0
     let v12 := mul v11 v11
     let v13 := mul v12 v0
     v13) = power mul one x 239 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v0
  let v5 := mul v4 v4
  let v6 := mul v5 v5
  let v7 := mul v6 v0
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  let v10 := mul v9 v9
  let v11 := mul v10 v0
  let v12 := mul v11 v11
  let v13 := mul v12 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 7 := combine mul one x assoc right h3 h0
  have h5 : v5 = power mul one x 14 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 28 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 29 := combine mul one x assoc right h6 h0
  have h8 : v8 = power mul one x 58 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 59 := combine mul one x assoc right h8 h0
  have h10 : v10 = power mul one x 118 := combine mul one x assoc right h9 h9
  have h11 : v11 = power mul one x 119 := combine mul one x assoc right h10 h0
  have h12 : v12 = power mul one x 238 := combine mul one x assoc right h11 h11
  have h13 : v13 = power mul one x 239 := combine mul one x assoc right h12 h0
  exact h13

theorem chain_101 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v0
     let v3 := mul v2 v2
     let v4 := mul v3 v3
     let v5 := mul v4 v4
     let v6 := mul v5 v0
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v0
     v9) = power mul one x 101 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v0
  let v3 := mul v2 v2
  let v4 := mul v3 v3
  let v5 := mul v4 v4
  let v6 := mul v5 v0
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v0
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 3 := combine mul one x assoc right h1 h0
  have h3 : v3 = power mul one x 6 := combine mul one x assoc right h2 h2
  have h4 : v4 = power mul one x 12 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 24 := combine mul one x assoc right h4 h4
  have h6 : v6 = power mul one x 25 := combine mul one x assoc right h5 h0
  have h7 : v7 = power mul one x 50 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 100 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 101 := combine mul one x assoc right h8 h0
  exact h9

theorem chain_176 {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :
    (let v0 := x
     let v1 := mul v0 v0
     let v2 := mul v1 v1
     let v3 := mul v2 v0
     let v4 := mul v3 v3
     let v5 := mul v4 v0
     let v6 := mul v5 v5
     let v7 := mul v6 v6
     let v8 := mul v7 v7
     let v9 := mul v8 v8
     v9) = power mul one x 176 := by
  let v0 := x
  let v1 := mul v0 v0
  let v2 := mul v1 v1
  let v3 := mul v2 v0
  let v4 := mul v3 v3
  let v5 := mul v4 v0
  let v6 := mul v5 v5
  let v7 := mul v6 v6
  let v8 := mul v7 v7
  let v9 := mul v8 v8
  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]
  have h1 : v1 = power mul one x 2 := combine mul one x assoc right h0 h0
  have h2 : v2 = power mul one x 4 := combine mul one x assoc right h1 h1
  have h3 : v3 = power mul one x 5 := combine mul one x assoc right h2 h0
  have h4 : v4 = power mul one x 10 := combine mul one x assoc right h3 h3
  have h5 : v5 = power mul one x 11 := combine mul one x assoc right h4 h0
  have h6 : v6 = power mul one x 22 := combine mul one x assoc right h5 h5
  have h7 : v7 = power mul one x 44 := combine mul one x assoc right h6 h6
  have h8 : v8 = power mul one x 88 := combine mul one x assoc right h7 h7
  have h9 : v9 = power mul one x 176 := combine mul one x assoc right h8 h8
  exact h9
end OmegaR11
