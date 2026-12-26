import Std
namespace OmegaR5
inductive Gate where
  | x (a : Nat)
  | cx (a b : Nat)
  | ccx (a b c : Nat)
  | swap (a b : Nat)
  | z (a : Nat)
  | cz (a b : Nat)
  | ccz (a b c : Nat)
  | neg
  deriving Repr
def flip (x a : Nat) : Nat := x ^^^ (2^a)
def bit (x a : Nat) : Bool := (x / (2^a)) % 2 == 1
def applyGate (s : Nat × Bool) (g : Gate) : Nat × Bool :=
  let (x,p) := s
  match g with
  | .x a => (flip x a,p)
  | .cx a b => (if bit x a then flip x b else x,p)
  | .ccx a b c => (if bit x a && bit x b then flip x c else x,p)
  | .swap a b => (if bit x a != bit x b then flip (flip x a) b else x,p)
  | .z a => (x,p != bit x a)
  | .cz a b => (x,p != (bit x a && bit x b))
  | .ccz a b c => (x,p != (bit x a && bit x b && bit x c))
  | .neg => (x,!p)
def run (gs : List Gate) (x : Nat) : Nat × Bool := gs.foldl applyGate (x,false)

def tensorEntry (ts : List (Nat × Nat × Nat)) (i j : Nat) : Nat :=
  ts.foldl (fun v t => if bit t.1 i && bit t.2.1 j then v ^^^ t.2.2 else v) 0

def cp (a : Bool) (x z : Bool) : Bool × Bool := if a then (z,x) else (x,z)

theorem pivot_involution (a x z : Bool) : cp a (cp a x z).1 (cp a x z).2 = (x,z) := by cases a <;> cases x <;> cases z <;> decide

def t2 : List (Nat × Nat × Nat) := [(1,1,3), (2,2,1), (3,3,2)]
theorem t2_0_0 : tensorEntry t2 0 0 = 1 := by decide
theorem t2_0_1 : tensorEntry t2 0 1 = 2 := by decide
theorem t2_1_0 : tensorEntry t2 1 0 = 2 := by decide
theorem t2_1_1 : tensorEntry t2 1 1 = 3 := by decide
def t3 : List (Nat × Nat × Nat) := [(1,1,2), (4,4,4), (7,7,5), (5,5,1), (6,6,6), (3,3,7)]
theorem t3_0_0 : tensorEntry t3 0 0 = 1 := by decide
theorem t3_0_1 : tensorEntry t3 0 1 = 2 := by decide
theorem t3_0_2 : tensorEntry t3 0 2 = 4 := by decide
theorem t3_1_0 : tensorEntry t3 1 0 = 2 := by decide
theorem t3_1_1 : tensorEntry t3 1 1 = 4 := by decide
theorem t3_1_2 : tensorEntry t3 1 2 = 3 := by decide
theorem t3_2_0 : tensorEntry t3 2 0 = 4 := by decide
theorem t3_2_1 : tensorEntry t3 2 1 = 3 := by decide
theorem t3_2_2 : tensorEntry t3 2 2 = 6 := by decide
def t6 : List (Nat × Nat × Nat) := [(25,25,42), (56,56,9), (33,33,35), (23,23,13), (32,32,14), (55,55,3), (29,29,34), (30,30,16), (3,3,50), (19,19,62), (6,6,22), (21,21,40), (28,28,23), (48,48,18), (44,44,5)]
theorem t6_0_0 : tensorEntry t6 0 0 = 1 := by decide
theorem t6_0_1 : tensorEntry t6 0 1 = 2 := by decide
theorem t6_0_2 : tensorEntry t6 0 2 = 4 := by decide
theorem t6_0_3 : tensorEntry t6 0 3 = 8 := by decide
theorem t6_0_4 : tensorEntry t6 0 4 = 16 := by decide
theorem t6_0_5 : tensorEntry t6 0 5 = 32 := by decide
theorem t6_1_0 : tensorEntry t6 1 0 = 2 := by decide
theorem t6_1_1 : tensorEntry t6 1 1 = 4 := by decide
theorem t6_1_2 : tensorEntry t6 1 2 = 8 := by decide
theorem t6_1_3 : tensorEntry t6 1 3 = 16 := by decide
theorem t6_1_4 : tensorEntry t6 1 4 = 32 := by decide
theorem t6_1_5 : tensorEntry t6 1 5 = 3 := by decide
theorem t6_2_0 : tensorEntry t6 2 0 = 4 := by decide
theorem t6_2_1 : tensorEntry t6 2 1 = 8 := by decide
theorem t6_2_2 : tensorEntry t6 2 2 = 16 := by decide
theorem t6_2_3 : tensorEntry t6 2 3 = 32 := by decide
theorem t6_2_4 : tensorEntry t6 2 4 = 3 := by decide
theorem t6_2_5 : tensorEntry t6 2 5 = 6 := by decide
theorem t6_3_0 : tensorEntry t6 3 0 = 8 := by decide
theorem t6_3_1 : tensorEntry t6 3 1 = 16 := by decide
theorem t6_3_2 : tensorEntry t6 3 2 = 32 := by decide
theorem t6_3_3 : tensorEntry t6 3 3 = 3 := by decide
theorem t6_3_4 : tensorEntry t6 3 4 = 6 := by decide
theorem t6_3_5 : tensorEntry t6 3 5 = 12 := by decide
theorem t6_4_0 : tensorEntry t6 4 0 = 16 := by decide
theorem t6_4_1 : tensorEntry t6 4 1 = 32 := by decide
theorem t6_4_2 : tensorEntry t6 4 2 = 3 := by decide
theorem t6_4_3 : tensorEntry t6 4 3 = 6 := by decide
theorem t6_4_4 : tensorEntry t6 4 4 = 12 := by decide
theorem t6_4_5 : tensorEntry t6 4 5 = 24 := by decide
theorem t6_5_0 : tensorEntry t6 5 0 = 32 := by decide
theorem t6_5_1 : tensorEntry t6 5 1 = 3 := by decide
theorem t6_5_2 : tensorEntry t6 5 2 = 6 := by decide
theorem t6_5_3 : tensorEntry t6 5 3 = 12 := by decide
theorem t6_5_4 : tensorEntry t6 5 4 = 24 := by decide
theorem t6_5_5 : tensorEntry t6 5 5 = 48 := by decide
def t12 : List (Nat × Nat × Nat) := [(321,321,3794), (2016,2016,3283), (1969,1969,1447), (1697,1697,2420), (1776,1776,513), (81,81,2933), (3855,3855,3672), (608,608,1197), (3903,3903,3494), (3439,3439,2315), (48,48,2805), (3423,3423,1022), (2617,2617,3125), (1636,1636,460), (1207,1207,301), (3165,3165,225), (3726,3726,3577), (723,723,3352), (3879,3879,2355), (156,156,3519), (1993,1993,2384), (4027,4027,1263), (2286,2286,1164), (1877,1877,99), (393,393,1900), (510,510,845), (835,835,439), (119,119,762), (714,714,1057), (701,701,1755), (3943,3943,1272), (3982,3982,2313), (2069,2069,1275), (233,233,3570), (1906,1906,3569), (1947,1947,3), (729,729,1457), (218,218,2791), (829,829,415), (515,515,2936), (484,484,3926), (999,999,1070)]
theorem t12_0_0 : tensorEntry t12 0 0 = 1 := by decide
theorem t12_0_1 : tensorEntry t12 0 1 = 2 := by decide
theorem t12_0_2 : tensorEntry t12 0 2 = 4 := by decide
theorem t12_0_3 : tensorEntry t12 0 3 = 8 := by decide
theorem t12_0_4 : tensorEntry t12 0 4 = 16 := by decide
theorem t12_0_5 : tensorEntry t12 0 5 = 32 := by decide
theorem t12_0_6 : tensorEntry t12 0 6 = 64 := by decide
theorem t12_0_7 : tensorEntry t12 0 7 = 128 := by decide
theorem t12_0_8 : tensorEntry t12 0 8 = 256 := by decide
theorem t12_0_9 : tensorEntry t12 0 9 = 512 := by decide
theorem t12_0_10 : tensorEntry t12 0 10 = 1024 := by decide
theorem t12_0_11 : tensorEntry t12 0 11 = 2048 := by decide
theorem t12_1_0 : tensorEntry t12 1 0 = 2 := by decide
theorem t12_1_1 : tensorEntry t12 1 1 = 4 := by decide
theorem t12_1_2 : tensorEntry t12 1 2 = 8 := by decide
theorem t12_1_3 : tensorEntry t12 1 3 = 16 := by decide
theorem t12_1_4 : tensorEntry t12 1 4 = 32 := by decide
theorem t12_1_5 : tensorEntry t12 1 5 = 64 := by decide
theorem t12_1_6 : tensorEntry t12 1 6 = 128 := by decide
theorem t12_1_7 : tensorEntry t12 1 7 = 256 := by decide
theorem t12_1_8 : tensorEntry t12 1 8 = 512 := by decide
theorem t12_1_9 : tensorEntry t12 1 9 = 1024 := by decide
theorem t12_1_10 : tensorEntry t12 1 10 = 2048 := by decide
theorem t12_1_11 : tensorEntry t12 1 11 = 83 := by decide
theorem t12_2_0 : tensorEntry t12 2 0 = 4 := by decide
theorem t12_2_1 : tensorEntry t12 2 1 = 8 := by decide
theorem t12_2_2 : tensorEntry t12 2 2 = 16 := by decide
theorem t12_2_3 : tensorEntry t12 2 3 = 32 := by decide
theorem t12_2_4 : tensorEntry t12 2 4 = 64 := by decide
theorem t12_2_5 : tensorEntry t12 2 5 = 128 := by decide
theorem t12_2_6 : tensorEntry t12 2 6 = 256 := by decide
theorem t12_2_7 : tensorEntry t12 2 7 = 512 := by decide
theorem t12_2_8 : tensorEntry t12 2 8 = 1024 := by decide
theorem t12_2_9 : tensorEntry t12 2 9 = 2048 := by decide
theorem t12_2_10 : tensorEntry t12 2 10 = 83 := by decide
theorem t12_2_11 : tensorEntry t12 2 11 = 166 := by decide
theorem t12_3_0 : tensorEntry t12 3 0 = 8 := by decide
theorem t12_3_1 : tensorEntry t12 3 1 = 16 := by decide
theorem t12_3_2 : tensorEntry t12 3 2 = 32 := by decide
theorem t12_3_3 : tensorEntry t12 3 3 = 64 := by decide
theorem t12_3_4 : tensorEntry t12 3 4 = 128 := by decide
theorem t12_3_5 : tensorEntry t12 3 5 = 256 := by decide
theorem t12_3_6 : tensorEntry t12 3 6 = 512 := by decide
theorem t12_3_7 : tensorEntry t12 3 7 = 1024 := by decide
theorem t12_3_8 : tensorEntry t12 3 8 = 2048 := by decide
theorem t12_3_9 : tensorEntry t12 3 9 = 83 := by decide
theorem t12_3_10 : tensorEntry t12 3 10 = 166 := by decide
theorem t12_3_11 : tensorEntry t12 3 11 = 332 := by decide
theorem t12_4_0 : tensorEntry t12 4 0 = 16 := by decide
theorem t12_4_1 : tensorEntry t12 4 1 = 32 := by decide
theorem t12_4_2 : tensorEntry t12 4 2 = 64 := by decide
theorem t12_4_3 : tensorEntry t12 4 3 = 128 := by decide
theorem t12_4_4 : tensorEntry t12 4 4 = 256 := by decide
theorem t12_4_5 : tensorEntry t12 4 5 = 512 := by decide
theorem t12_4_6 : tensorEntry t12 4 6 = 1024 := by decide
theorem t12_4_7 : tensorEntry t12 4 7 = 2048 := by decide
theorem t12_4_8 : tensorEntry t12 4 8 = 83 := by decide
theorem t12_4_9 : tensorEntry t12 4 9 = 166 := by decide
theorem t12_4_10 : tensorEntry t12 4 10 = 332 := by decide
theorem t12_4_11 : tensorEntry t12 4 11 = 664 := by decide
theorem t12_5_0 : tensorEntry t12 5 0 = 32 := by decide
theorem t12_5_1 : tensorEntry t12 5 1 = 64 := by decide
theorem t12_5_2 : tensorEntry t12 5 2 = 128 := by decide
theorem t12_5_3 : tensorEntry t12 5 3 = 256 := by decide
theorem t12_5_4 : tensorEntry t12 5 4 = 512 := by decide
theorem t12_5_5 : tensorEntry t12 5 5 = 1024 := by decide
theorem t12_5_6 : tensorEntry t12 5 6 = 2048 := by decide
theorem t12_5_7 : tensorEntry t12 5 7 = 83 := by decide
theorem t12_5_8 : tensorEntry t12 5 8 = 166 := by decide
theorem t12_5_9 : tensorEntry t12 5 9 = 332 := by decide
theorem t12_5_10 : tensorEntry t12 5 10 = 664 := by decide
theorem t12_5_11 : tensorEntry t12 5 11 = 1328 := by decide
theorem t12_6_0 : tensorEntry t12 6 0 = 64 := by decide
theorem t12_6_1 : tensorEntry t12 6 1 = 128 := by decide
theorem t12_6_2 : tensorEntry t12 6 2 = 256 := by decide
theorem t12_6_3 : tensorEntry t12 6 3 = 512 := by decide
theorem t12_6_4 : tensorEntry t12 6 4 = 1024 := by decide
theorem t12_6_5 : tensorEntry t12 6 5 = 2048 := by decide
theorem t12_6_6 : tensorEntry t12 6 6 = 83 := by decide
theorem t12_6_7 : tensorEntry t12 6 7 = 166 := by decide
theorem t12_6_8 : tensorEntry t12 6 8 = 332 := by decide
theorem t12_6_9 : tensorEntry t12 6 9 = 664 := by decide
theorem t12_6_10 : tensorEntry t12 6 10 = 1328 := by decide
theorem t12_6_11 : tensorEntry t12 6 11 = 2656 := by decide
theorem t12_7_0 : tensorEntry t12 7 0 = 128 := by decide
theorem t12_7_1 : tensorEntry t12 7 1 = 256 := by decide
theorem t12_7_2 : tensorEntry t12 7 2 = 512 := by decide
theorem t12_7_3 : tensorEntry t12 7 3 = 1024 := by decide
theorem t12_7_4 : tensorEntry t12 7 4 = 2048 := by decide
theorem t12_7_5 : tensorEntry t12 7 5 = 83 := by decide
theorem t12_7_6 : tensorEntry t12 7 6 = 166 := by decide
theorem t12_7_7 : tensorEntry t12 7 7 = 332 := by decide
theorem t12_7_8 : tensorEntry t12 7 8 = 664 := by decide
theorem t12_7_9 : tensorEntry t12 7 9 = 1328 := by decide
theorem t12_7_10 : tensorEntry t12 7 10 = 2656 := by decide
theorem t12_7_11 : tensorEntry t12 7 11 = 1171 := by decide
theorem t12_8_0 : tensorEntry t12 8 0 = 256 := by decide
theorem t12_8_1 : tensorEntry t12 8 1 = 512 := by decide
theorem t12_8_2 : tensorEntry t12 8 2 = 1024 := by decide
theorem t12_8_3 : tensorEntry t12 8 3 = 2048 := by decide
theorem t12_8_4 : tensorEntry t12 8 4 = 83 := by decide
theorem t12_8_5 : tensorEntry t12 8 5 = 166 := by decide
theorem t12_8_6 : tensorEntry t12 8 6 = 332 := by decide
theorem t12_8_7 : tensorEntry t12 8 7 = 664 := by decide
theorem t12_8_8 : tensorEntry t12 8 8 = 1328 := by decide
theorem t12_8_9 : tensorEntry t12 8 9 = 2656 := by decide
theorem t12_8_10 : tensorEntry t12 8 10 = 1171 := by decide
theorem t12_8_11 : tensorEntry t12 8 11 = 2342 := by decide
theorem t12_9_0 : tensorEntry t12 9 0 = 512 := by decide
theorem t12_9_1 : tensorEntry t12 9 1 = 1024 := by decide
theorem t12_9_2 : tensorEntry t12 9 2 = 2048 := by decide
theorem t12_9_3 : tensorEntry t12 9 3 = 83 := by decide
theorem t12_9_4 : tensorEntry t12 9 4 = 166 := by decide
theorem t12_9_5 : tensorEntry t12 9 5 = 332 := by decide
theorem t12_9_6 : tensorEntry t12 9 6 = 664 := by decide
theorem t12_9_7 : tensorEntry t12 9 7 = 1328 := by decide
theorem t12_9_8 : tensorEntry t12 9 8 = 2656 := by decide
theorem t12_9_9 : tensorEntry t12 9 9 = 1171 := by decide
theorem t12_9_10 : tensorEntry t12 9 10 = 2342 := by decide
theorem t12_9_11 : tensorEntry t12 9 11 = 543 := by decide
theorem t12_10_0 : tensorEntry t12 10 0 = 1024 := by decide
theorem t12_10_1 : tensorEntry t12 10 1 = 2048 := by decide
theorem t12_10_2 : tensorEntry t12 10 2 = 83 := by decide
theorem t12_10_3 : tensorEntry t12 10 3 = 166 := by decide
theorem t12_10_4 : tensorEntry t12 10 4 = 332 := by decide
theorem t12_10_5 : tensorEntry t12 10 5 = 664 := by decide
theorem t12_10_6 : tensorEntry t12 10 6 = 1328 := by decide
theorem t12_10_7 : tensorEntry t12 10 7 = 2656 := by decide
theorem t12_10_8 : tensorEntry t12 10 8 = 1171 := by decide
theorem t12_10_9 : tensorEntry t12 10 9 = 2342 := by decide
theorem t12_10_10 : tensorEntry t12 10 10 = 543 := by decide
theorem t12_10_11 : tensorEntry t12 10 11 = 1086 := by decide
theorem t12_11_0 : tensorEntry t12 11 0 = 2048 := by decide
theorem t12_11_1 : tensorEntry t12 11 1 = 83 := by decide
theorem t12_11_2 : tensorEntry t12 11 2 = 166 := by decide
theorem t12_11_3 : tensorEntry t12 11 3 = 332 := by decide
theorem t12_11_4 : tensorEntry t12 11 4 = 664 := by decide
theorem t12_11_5 : tensorEntry t12 11 5 = 1328 := by decide
theorem t12_11_6 : tensorEntry t12 11 6 = 2656 := by decide
theorem t12_11_7 : tensorEntry t12 11 7 = 1171 := by decide
theorem t12_11_8 : tensorEntry t12 11 8 = 2342 := by decide
theorem t12_11_9 : tensorEntry t12 11 9 = 543 := by decide
theorem t12_11_10 : tensorEntry t12 11 10 = 1086 := by decide
theorem t12_11_11 : tensorEntry t12 11 11 = 2172 := by decide
theorem gf8_inverse : (List.range 8).map (fun x => (run [.ccx 0 2 1, .cx 2 0, .cx 1 2, .ccx 1 2 0, .ccx 0 2 1] x).1) = [0, 1, 5, 6, 7, 2, 3, 4] := by decide
end OmegaR5
