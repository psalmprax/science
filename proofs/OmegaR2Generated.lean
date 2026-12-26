import Std
namespace OmegaR2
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

theorem rewrite_0 : (List.range 8).map (run [.ccx 0 1 2, .cx 1 0, .x 0, .x 1]) = (List.range 8).map (run [.ccx 0 1 2, .x 1, .cx 1 0]) := by decide

theorem rewrite_1 : (List.range 8).map (run [.ccx 0 1 2, .cx 1 0, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.ccx 0 1 2, .x 1, .cx 1 0, .x 2]) := by decide

theorem rewrite_2 : (List.range 8).map (run [.ccx 0 2 1, .cx 2 0, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.ccx 0 2 1, .x 2, .cx 2 0, .x 1]) := by decide

theorem rewrite_3 : (List.range 8).map (run [.ccx 1 2 0, .cx 2 1, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.x 0, .ccx 1 2 0, .x 2, .cx 2 1]) := by decide

theorem rewrite_4 : (List.range 8).map (run [.cx 0 1, .ccx 0 1 2, .cx 0 1]) = (List.range 8).map (run [.cx 0 2, .ccx 0 1 2]) := by decide

theorem rewrite_5 : (List.range 8).map (run [.cx 0 1, .x 0, .ccx 0 1 2, .x 1]) = (List.range 8).map (run [.x 0, .ccx 0 1 2, .cx 0 1]) := by decide

theorem rewrite_6 : (List.range 8).map (run [.cx 0 1, .x 0, .ccx 0 1 2, .x 1, .x 0]) = (List.range 8).map (run [.cx 1 2, .cx 0 1, .x 1, .ccx 0 1 2]) := by decide

theorem rewrite_7 : (List.range 8).map (run [.cx 0 2, .x 0, .x 2, .ccx 0 2 1]) = (List.range 8).map (run [.x 0, .cx 0 2, .ccx 0 2 1]) := by decide

theorem rewrite_8 : (List.range 8).map (run [.cx 1 2, .x 1, .ccx 1 2 0, .x 2]) = (List.range 8).map (run [.x 1, .ccx 1 2 0, .cx 1 2]) := by decide

theorem rewrite_9 : (List.range 8).map (run [.cx 1 2, .x 1, .ccx 1 2 0, .x 2, .x 1]) = (List.range 8).map (run [.cx 2 0, .cx 1 2, .x 2, .ccx 1 2 0]) := by decide

theorem rewrite_10 : (List.range 8).map (run [.cx 2 0, .x 2, .ccx 0 2 1, .x 0]) = (List.range 8).map (run [.x 2, .ccx 0 2 1, .cx 2 0]) := by decide

theorem rewrite_11 : (List.range 8).map (run [.cx 2 0, .x 2, .ccx 0 2 1, .x 0, .x 2]) = (List.range 8).map (run [.cx 0 1, .cx 2 0, .x 0, .ccx 0 2 1]) := by decide

theorem rewrite_12 : (List.range 8).map (run [.cx 2 0, .x 2, .ccx 0 2 1, .x 1, .x 0]) = (List.range 8).map (run [.cx 2 1, .x 2, .cx 2 0, .ccx 0 2 1]) := by decide

theorem rewrite_13 : (List.range 8).map (run [.cx 2 0, .x 2, .ccx 0 2 1, .x 1, .x 0, .x 2]) = (List.range 8).map (run [.x 0, .cx 0 1, .cx 2 0, .ccx 0 2 1]) := by decide

theorem rewrite_14 : (List.range 8).map (run [.cx 2 1, .x 2, .ccx 1 2 0, .x 1]) = (List.range 8).map (run [.x 2, .ccx 1 2 0, .cx 2 1]) := by decide

theorem rewrite_15 : (List.range 8).map (run [.cx 2 1, .x 2, .ccx 1 2 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 1 0, .cx 2 1, .x 1, .ccx 1 2 0]) := by decide

theorem rewrite_16 : (List.range 8).map (run [.x 0, .ccx 0 1 2, .x 0]) = (List.range 8).map (run [.cx 1 2, .ccx 0 1 2]) := by decide

theorem rewrite_17 : (List.range 8).map (run [.x 0, .ccx 0 1 2, .x 1, .x 0]) = (List.range 8).map (run [.cx 1 2, .ccx 0 1 2, .x 1]) := by decide

theorem rewrite_18 : (List.range 8).map (run [.x 0, .ccx 0 2 1, .cx 2 0, .x 0, .x 1]) = (List.range 8).map (run [.cx 2 0, .x 1, .ccx 0 2 1]) := by decide

theorem rewrite_19 : (List.range 8).map (run [.x 0, .ccx 0 2 1, .cx 2 0, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 2 0, .x 1, .ccx 0 2 1, .x 2]) := by decide

theorem rewrite_20 : (List.range 8).map (run [.x 0, .ccx 0 2 1, .x 0]) = (List.range 8).map (run [.cx 2 1, .ccx 0 2 1]) := by decide

theorem rewrite_21 : (List.range 8).map (run [.x 0, .ccx 0 2 1, .x 0, .x 1]) = (List.range 8).map (run [.cx 2 1, .x 1, .ccx 0 2 1]) := by decide

theorem rewrite_22 : (List.range 8).map (run [.x 0, .ccz 0 1 2, .x 0]) = (List.range 8).map (run [.ccz 0 1 2, .cz 1 2]) := by decide

theorem rewrite_23 : (List.range 8).map (run [.x 0, .x 1, .ccx 0 1 2, .cx 1 0, .x 0, .x 1]) = (List.range 8).map (run [.cx 1 0, .x 0, .cx 0 2, .ccx 0 1 2]) := by decide

theorem rewrite_24 : (List.range 8).map (run [.x 0, .x 1, .ccx 0 1 2, .cx 1 0, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 1 0, .cx 0 2, .x 0, .ccx 0 1 2]) := by decide

theorem rewrite_25 : (List.range 8).map (run [.x 0, .x 1, .ccx 0 1 2, .x 1]) = (List.range 8).map (run [.x 0, .cx 0 2, .ccx 0 1 2]) := by decide

theorem rewrite_26 : (List.range 8).map (run [.x 0, .x 1, .ccx 0 1 2, .x 2, .x 1]) = (List.range 8).map (run [.cx 0 2, .x 0, .ccx 0 1 2]) := by decide

theorem rewrite_27 : (List.range 8).map (run [.x 0, .x 1, .ccx 0 1 2, .x 2, .x 1, .x 0]) = (List.range 8).map (run [.cx 1 2, .cx 0 2, .ccx 0 1 2]) := by decide

theorem rewrite_28 : (List.range 8).map (run [.x 0, .x 1, .ccz 0 1 2, .cx 1 2, .x 0]) = (List.range 8).map (run [.x 1, .ccz 0 1 2, .cz 1 2, .cx 1 2]) := by decide

theorem rewrite_29 : (List.range 8).map (run [.x 0, .x 1, .ccz 0 1 2, .x 1]) = (List.range 8).map (run [.x 0, .ccz 0 1 2, .cz 0 2]) := by decide

theorem rewrite_30 : (List.range 8).map (run [.x 0, .x 1, .ccz 0 1 2, .x 1, .x 0]) = (List.range 8).map (run [.ccz 0 1 2, .cz 0 2, .cz 1 2, .z 2]) := by decide

theorem rewrite_31 : (List.range 8).map (run [.x 0, .x 2, .ccx 0 2 1, .cx 2 0, .x 0, .x 1]) = (List.range 8).map (run [.x 2, .cx 2 0, .x 1, .ccx 0 2 1]) := by decide

theorem rewrite_32 : (List.range 8).map (run [.x 0, .x 2, .ccx 0 2 1, .cx 2 0, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 2 0, .cx 0 1, .x 0, .ccx 0 2 1]) := by decide

theorem rewrite_33 : (List.range 8).map (run [.x 0, .x 2, .ccx 0 2 1, .x 2]) = (List.range 8).map (run [.x 0, .cx 0 1, .ccx 0 2 1]) := by decide

theorem rewrite_34 : (List.range 8).map (run [.x 0, .x 2, .ccx 0 2 1, .x 2, .x 1, .cx 2 0]) = (List.range 8).map (run [.cx 2 0, .cx 0 1, .x 0, .ccx 0 2 1]) := by decide

theorem rewrite_35 : (List.range 8).map (run [.x 1, .ccx 0 1 2, .cx 1 0, .x 0, .x 1]) = (List.range 8).map (run [.cx 1 0, .cx 0 2, .ccx 0 1 2]) := by decide

theorem rewrite_36 : (List.range 8).map (run [.x 1, .ccx 0 1 2, .cx 1 0, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 1 0, .cx 0 2, .x 2, .ccx 0 1 2]) := by decide

theorem rewrite_37 : (List.range 8).map (run [.x 1, .ccx 0 1 2, .x 1]) = (List.range 8).map (run [.cx 0 2, .ccx 0 1 2]) := by decide

theorem rewrite_38 : (List.range 8).map (run [.x 1, .ccx 0 1 2, .x 2, .x 1]) = (List.range 8).map (run [.cx 0 2, .x 2, .ccx 0 1 2]) := by decide

theorem rewrite_39 : (List.range 8).map (run [.x 1, .ccx 0 1 2, .x 2, .x 1, .x 0]) = (List.range 8).map (run [.ccx 0 1 2, .x 0, .cx 0 2]) := by decide

theorem rewrite_40 : (List.range 8).map (run [.x 1, .ccx 1 2 0, .cx 2 1, .x 0, .x 1]) = (List.range 8).map (run [.cx 2 1, .x 0, .ccx 1 2 0]) := by decide

theorem rewrite_41 : (List.range 8).map (run [.x 1, .ccx 1 2 0, .cx 2 1, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 2 1, .x 0, .ccx 1 2 0, .x 2]) := by decide

theorem rewrite_42 : (List.range 8).map (run [.x 1, .ccx 1 2 0, .x 1]) = (List.range 8).map (run [.cx 2 0, .ccx 1 2 0]) := by decide

theorem rewrite_43 : (List.range 8).map (run [.x 1, .ccx 1 2 0, .x 2, .x 1]) = (List.range 8).map (run [.cx 2 0, .ccx 1 2 0, .x 2]) := by decide

theorem rewrite_44 : (List.range 8).map (run [.x 1, .ccz 0 1 2, .x 1]) = (List.range 8).map (run [.ccz 0 1 2, .cz 0 2]) := by decide

theorem rewrite_45 : (List.range 8).map (run [.x 1, .ccz 0 1 2, .x 1, .x 0]) = (List.range 8).map (run [.ccz 0 1 2, .cz 0 2, .x 0]) := by decide

theorem rewrite_46 : (List.range 8).map (run [.x 1, .x 2, .ccx 1 2 0, .cx 2 1, .x 0, .x 1]) = (List.range 8).map (run [.x 0, .x 2, .cx 2 1, .ccx 1 2 0]) := by decide

theorem rewrite_47 : (List.range 8).map (run [.x 1, .x 2, .ccx 1 2 0, .cx 2 1, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 2 1, .cx 1 0, .x 1, .ccx 1 2 0]) := by decide

theorem rewrite_48 : (List.range 8).map (run [.x 2, .ccx 0 2 1, .cx 2 0, .x 0, .x 1]) = (List.range 8).map (run [.cx 2 0, .x 1, .x 2, .ccx 0 2 1]) := by decide

theorem rewrite_49 : (List.range 8).map (run [.x 2, .ccx 0 2 1, .cx 2 0, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 2 0, .cx 0 1, .x 1, .ccx 0 2 1]) := by decide

theorem rewrite_50 : (List.range 8).map (run [.x 2, .ccx 0 2 1, .x 0, .x 2]) = (List.range 8).map (run [.cx 0 1, .ccx 0 2 1, .x 0]) := by decide

theorem rewrite_51 : (List.range 8).map (run [.x 2, .ccx 0 2 1, .x 1, .x 0, .x 2]) = (List.range 8).map (run [.ccx 0 2 1, .x 0, .cx 0 1]) := by decide

theorem rewrite_52 : (List.range 8).map (run [.x 2, .ccx 0 2 1, .x 2]) = (List.range 8).map (run [.cx 0 1, .ccx 0 2 1]) := by decide

theorem rewrite_53 : (List.range 8).map (run [.x 2, .ccx 0 2 1, .x 2, .x 1, .cx 2 0]) = (List.range 8).map (run [.cx 2 0, .cx 0 1, .x 1, .ccx 0 2 1]) := by decide

theorem rewrite_54 : (List.range 8).map (run [.x 2, .ccx 1 2 0, .cx 2 1, .x 0, .x 1]) = (List.range 8).map (run [.cx 2 1, .x 0, .x 2, .ccx 1 2 0]) := by decide

theorem rewrite_55 : (List.range 8).map (run [.x 2, .ccx 1 2 0, .cx 2 1, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 2 1, .cx 1 0, .x 0, .ccx 1 2 0]) := by decide

theorem rewrite_56 : (List.range 8).map (run [.x 2, .ccx 1 2 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 1 0, .ccx 1 2 0, .x 1]) := by decide

theorem rewrite_57 : (List.range 8).map (run [.x 2, .ccx 1 2 0, .x 2]) = (List.range 8).map (run [.cx 1 0, .ccx 1 2 0]) := by decide

theorem rewrite_58 : (List.range 8).map (run [.x 2, .x 0, .ccx 0 2 1, .cx 2 0, .x 0, .x 1]) = (List.range 8).map (run [.x 2, .cx 2 0, .x 1, .ccx 0 2 1]) := by decide

theorem rewrite_59 : (List.range 8).map (run [.x 2, .x 0, .ccx 0 2 1, .cx 2 0, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 2 0, .cx 0 1, .x 0, .ccx 0 2 1]) := by decide

theorem rewrite_60 : (List.range 8).map (run [.x 2, .x 1, .ccx 1 2 0, .cx 2 1, .x 0, .x 1]) = (List.range 8).map (run [.x 0, .x 2, .cx 2 1, .ccx 1 2 0]) := by decide

theorem rewrite_61 : (List.range 8).map (run [.x 2, .x 1, .ccx 1 2 0, .cx 2 1, .x 0, .x 1, .x 2]) = (List.range 8).map (run [.cx 2 1, .cx 1 0, .x 1, .ccx 1 2 0]) := by decide

theorem rewrite_62 : (List.range 8).map (run [.x 2, .z 2, .x 0, .x 1, .ccz 0 1 2, .cx 1 2, .x 0]) = (List.range 8).map (run [.cx 1 2, .cz 1 2, .x 1, .ccz 0 1 2, .cz 0 1]) := by decide

theorem rewrite_63 : (List.range 8).map (run [.x 2, .z 2, .x 0, .x 1, .ccz 0 1 2, .cx 1 2, .x 0, .x 1]) = (List.range 8).map (run [.cz 0 2, .z 0, .cx 1 2, .ccz 0 1 2, .cz 1 2]) := by decide

theorem rewrite_64 : (List.range 8).map (run [.z 2, .x 0, .x 1, .ccz 0 1 2, .cx 1 2, .x 0]) = (List.range 8).map (run [.cz 1 2, .x 1, .ccz 0 1 2, .cx 1 2]) := by decide

theorem rewrite_65 : (List.range 8).map (run [.z 2, .x 0, .x 1, .ccz 0 1 2, .cx 1 2, .x 0, .x 1]) = (List.range 8).map (run [.ccz 0 1 2, .cz 0 2, .cz 1 2, .cx 1 2, .x 2]) := by decide

theorem rewrite_66 : (List.range 16).map (run [.cx 0 1, .ccx 0 1 3, .cx 0 1, .cx 2 1]) = (List.range 16).map (run [.ccx 0 1 3, .cx 2 1, .cx 0 3]) := by decide

theorem rewrite_67 : (List.range 16).map (run [.cx 0 1, .ccx 0 1 3, .cx 2 3, .cx 2 1, .cx 2 0]) = (List.range 16).map (run [.ccx 0 1 3, .cx 2 0, .cx 0 3, .cx 0 1]) := by decide

theorem rewrite_68 : (List.range 16).map (run [.cx 0 2, .x 2, .ccx 2 3 1, .x 2, .cx 0 2]) = (List.range 16).map (run [.cx 2 0, .ccx 0 3 1, .cx 2 0, .cx 3 1]) := by decide

theorem rewrite_69 : (List.range 16).map (run [.cx 1 0, .x 0, .ccx 0 2 3, .x 0, .cx 1 0]) = (List.range 16).map (run [.cx 1 0, .ccx 0 2 3, .cx 1 0, .cx 2 3]) := by decide

theorem rewrite_70 : (List.range 16).map (run [.cx 1 0, .x 0, .ccx 0 2 3, .x 0, .cx 1 0, .cx 0 3]) = (List.range 16).map (run [.cx 1 0, .ccx 0 2 3, .cx 1 0, .cx 0 3, .cx 2 3]) := by decide

theorem rewrite_71 : (List.range 16).map (run [.cx 1 0, .x 0, .ccx 0 3 2, .x 0, .cx 1 0]) = (List.range 16).map (run [.cx 1 0, .ccx 0 3 2, .cx 1 0, .cx 3 2]) := by decide

theorem rewrite_72 : (List.range 16).map (run [.cx 1 0, .x 0, .ccx 0 3 2, .x 0, .cx 1 0, .cx 0 2]) = (List.range 16).map (run [.cx 1 0, .ccx 0 3 2, .cx 1 0, .cx 0 2, .cx 3 2]) := by decide

theorem rewrite_73 : (List.range 16).map (run [.cx 1 0, .x 0, .cx 1 2, .x 2, .ccx 0 2 3, .x 2, .cx 1 2, .x 0, .cx 1 0]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .x 3, .cx 0 3, .cx 1 3]) := by decide

theorem rewrite_74 : (List.range 16).map (run [.cx 1 0, .x 3, .ccx 0 3 2, .x 3, .cx 1 0, .cx 1 2]) = (List.range 16).map (run [.cx 1 0, .ccx 0 3 2, .cx 1 0, .cx 0 2]) := by decide

theorem rewrite_75 : (List.range 16).map (run [.cx 1 0, .x 3, .ccx 0 3 2, .x 3, .cx 1 0, .cx 1 2, .x 2]) = (List.range 16).map (run [.cx 1 0, .ccx 0 3 2, .cx 1 0, .x 2, .cx 0 2]) := by decide

theorem rewrite_76 : (List.range 16).map (run [.cx 2 1, .cx 0 1, .ccx 0 1 3, .cx 0 1, .cx 2 1]) = (List.range 16).map (run [.cx 2 1, .ccx 0 1 3, .cx 2 1, .cx 0 3]) := by decide

theorem rewrite_77 : (List.range 16).map (run [.cx 2 1, .x 1, .ccx 0 1 3, .x 1, .cx 2 1]) = (List.range 16).map (run [.cx 2 1, .ccx 0 1 3, .cx 2 1, .cx 0 3]) := by decide

theorem rewrite_78 : (List.range 16).map (run [.cx 3 0, .x 0, .ccx 0 1 2, .x 0, .cx 3 0]) = (List.range 16).map (run [.cx 3 0, .ccx 0 1 2, .cx 3 0, .cx 1 2]) := by decide

theorem rewrite_79 : (List.range 16).map (run [.x 0, .ccx 0 3 1, .x 0, .x 1, .cx 2 1]) = (List.range 16).map (run [.ccx 0 3 1, .x 1, .cx 2 1, .cx 3 1]) := by decide

theorem rewrite_80 : (List.range 16).map (run [.x 0, .cx 0 1, .cx 0 2, .ccx 1 2 3, .cx 0 3, .cx 0 2, .cx 0 1, .x 0]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .cx 1 3]) := by decide

theorem rewrite_81 : (List.range 16).map (run [.x 0, .cx 1 0, .cx 1 2, .ccx 0 2 3, .cx 1 3, .cx 1 2, .cx 1 0, .x 0]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .cx 1 3]) := by decide

theorem rewrite_82 : (List.range 16).map (run [.x 0, .cx 1 0, .cx 1 3, .ccx 0 3 2, .cx 1 2, .cx 1 3, .cx 1 0, .x 0]) = (List.range 16).map (run [.cx 3 1, .cx 3 0, .ccx 0 1 2, .cx 3 0, .cx 3 1, .cx 1 2]) := by decide

theorem rewrite_83 : (List.range 16).map (run [.x 0, .cx 2 0, .cx 2 1, .ccx 0 1 3, .cx 2 3, .cx 2 1, .cx 2 0, .x 0]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .cx 1 3]) := by decide

theorem rewrite_84 : (List.range 16).map (run [.x 0, .cx 2 0, .cx 2 3, .ccx 0 3 1, .cx 2 1, .cx 2 3, .cx 2 0, .x 0]) = (List.range 16).map (run [.cx 3 2, .cx 3 0, .ccx 0 2 1, .cx 3 0, .cx 3 2, .cx 2 1]) := by decide

theorem rewrite_85 : (List.range 16).map (run [.x 0, .cx 3 0, .cx 3 1, .ccx 0 1 2, .cx 3 2, .cx 3 1, .cx 3 0, .x 0]) = (List.range 16).map (run [.cx 3 1, .cx 3 0, .ccx 0 1 2, .cx 3 0, .cx 3 1, .cx 1 2]) := by decide

theorem rewrite_86 : (List.range 16).map (run [.x 0, .cx 3 0, .cx 3 2, .ccx 0 2 1, .cx 3 1, .cx 3 2, .cx 3 0, .x 0]) = (List.range 16).map (run [.cx 3 2, .cx 3 0, .ccx 0 2 1, .cx 3 0, .cx 3 2, .cx 2 1]) := by decide

theorem rewrite_87 : (List.range 16).map (run [.x 0, .x 1, .ccz 0 1 3, .x 1, .x 0, .cx 2 3]) = (List.range 16).map (run [.z 3, .cz 0 3, .cz 1 3, .ccz 0 1 3, .cx 2 3]) := by decide

theorem rewrite_88 : (List.range 16).map (run [.x 1, .ccx 0 1 3, .cx 2 3, .cx 2 0, .cx 2 1, .x 1]) = (List.range 16).map (run [.ccx 0 1 3, .cx 2 1, .cx 2 0, .cx 0 3]) := by decide

theorem rewrite_89 : (List.range 16).map (run [.x 1, .ccx 0 1 3, .x 1, .cx 2 1]) = (List.range 16).map (run [.ccx 0 1 3, .cx 2 1, .cx 0 3]) := by decide

theorem rewrite_90 : (List.range 16).map (run [.x 1, .ccx 0 1 3, .x 1, .cx 2 1, .x 0]) = (List.range 16).map (run [.ccx 0 1 3, .cx 2 1, .cx 0 3, .x 0]) := by decide

theorem rewrite_91 : (List.range 16).map (run [.x 1, .cx 0 1, .cx 0 2, .ccx 1 2 3, .cx 0 3, .cx 0 2, .cx 0 1, .x 1]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .cx 0 3]) := by decide

theorem rewrite_92 : (List.range 16).map (run [.x 1, .cx 1 2, .cx 1 0, .ccx 0 2 3, .cx 1 3, .cx 1 0, .cx 1 2, .x 1]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .cx 0 3]) := by decide

theorem rewrite_93 : (List.range 16).map (run [.x 1, .cx 1 2, .cx 1 3, .ccx 2 3 0, .cx 1 0, .cx 1 3, .cx 1 2, .x 1]) = (List.range 16).map (run [.cx 3 2, .cx 3 1, .ccx 1 2 0, .cx 3 1, .cx 3 2, .cx 2 0]) := by decide

theorem rewrite_94 : (List.range 16).map (run [.x 1, .cx 2 0, .cx 2 1, .ccx 0 1 3, .cx 2 3, .cx 2 1, .cx 2 0, .x 1]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .cx 0 3]) := by decide

theorem rewrite_95 : (List.range 16).map (run [.x 1, .cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 3, .cx 2 0, .cx 2 1, .x 1]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .cx 0 3]) := by decide

theorem rewrite_96 : (List.range 16).map (run [.x 1, .cx 3 1, .cx 3 0, .ccx 0 1 2, .cx 3 2, .cx 3 0, .cx 3 1, .x 1]) = (List.range 16).map (run [.cx 3 1, .cx 3 0, .ccx 0 1 2, .cx 3 0, .cx 3 1, .cx 0 2]) := by decide

theorem rewrite_97 : (List.range 16).map (run [.x 1, .cx 3 1, .cx 3 2, .ccx 1 2 0, .cx 3 0, .cx 3 2, .cx 3 1, .x 1]) = (List.range 16).map (run [.cx 3 2, .cx 3 1, .ccx 1 2 0, .cx 3 1, .cx 3 2, .cx 2 0]) := by decide

theorem rewrite_98 : (List.range 16).map (run [.x 1, .x 0, .cx 0 1, .cx 0 2, .ccx 1 2 3, .cx 0 3, .cx 0 2, .cx 0 1, .x 0, .x 1]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .x 3, .cx 0 3, .cx 1 3, .cx 2 3]) := by decide

theorem rewrite_99 : (List.range 16).map (run [.x 2, .x 0, .cx 1 0, .cx 1 2, .ccx 0 2 3, .cx 1 3, .cx 1 2, .cx 1 0, .x 0, .x 2]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .x 3, .cx 0 3]) := by decide

theorem rewrite_100 : (List.range 16).map (run [.x 2, .x 0, .cx 3 0, .cx 3 2, .ccx 0 2 1, .cx 3 1, .cx 3 2, .cx 3 0, .x 0, .x 2]) = (List.range 16).map (run [.cx 3 2, .cx 3 0, .ccx 0 2 1, .cx 3 0, .cx 3 2, .x 1, .cx 0 1, .cx 2 1, .cx 3 1]) := by decide

theorem rewrite_101 : (List.range 16).map (run [.x 2, .x 1, .cx 1 2, .cx 1 0, .ccx 0 2 3, .cx 1 3, .cx 1 0, .cx 1 2, .x 1, .x 2]) = (List.range 16).map (run [.cx 2 1, .cx 2 0, .ccx 0 1 3, .cx 2 0, .cx 2 1, .x 3, .cx 1 3]) := by decide

theorem rewrite_102 : (List.range 16).map (run [.x 2, .x 1, .cx 1 2, .cx 1 3, .ccx 2 3 0, .cx 1 0, .cx 1 3, .cx 1 2, .x 1, .x 2]) = (List.range 16).map (run [.cx 3 2, .cx 3 1, .ccx 1 2 0, .cx 3 1, .cx 3 2, .x 0, .cx 1 0, .cx 2 0, .cx 3 0]) := by decide

theorem rewrite_103 : (List.range 16).map (run [.swap 0 2, .cx 1 2, .x 3, .cx 0 3, .cx 2 3, .ccx 0 2 3, .cx 1 2, .swap 0 2]) = (List.range 16).map (run [.cx 1 0, .ccx 0 2 3, .cx 1 0, .x 3, .cx 0 3, .cx 1 3, .cx 2 3]) := by decide

end OmegaR2
