import Mathlib.Analysis.SpecialFunctions.Complex.Log
import EmlOptimizer.Syntax

/-!
# EML Optimizer — Partial Semantics

Defines partial evaluation semantics over `ℂ` with explicit domain failures.

Design choice: use `Except EvalError ℂ` rather than raw total `Complex → Complex`
to avoid baking Lean's `Complex.log 0 = 0` into the object language meaning.
-/

open Complex

abbrev C := ℂ
abbrev Valuation (n : Nat) := Fin n → C
abbrev SideCond (n : Nat) := Valuation n → Prop

inductive EvalError
  | logZero
  | divZero
  | branchMismatch
  | unsupportedExtReal
  deriving Repr, DecidableEq, Inhabited

/-- Principal-branch logarithm, partial at zero. -/
noncomputable def plog? (z : C) : Except EvalError C :=
  if z = 0 then
    .error .logZero
  else
    .ok (Complex.log z)

/-- Partial reciprocal. -/
noncomputable def recip? (z : C) : Except EvalError C :=
  if z = 0 then
    .error .divZero
  else
    .ok z⁻¹

namespace BaseConst

noncomputable def denote : BaseConst → C
  | .pi     => (Real.pi : ℝ)
  | .e      => (Real.exp 1 : ℝ)
  | .i      => Complex.I
  | .negOne => (-1 : ℝ)
  | .one    => (1 : ℝ)
  | .two    => (2 : ℝ)

end BaseConst

namespace EmlExpr

variable {n : Nat}

/-- Strict partial semantics for EML. -/
noncomputable def eval? : EmlExpr n → Valuation n → Except EvalError C
  | .one,     _ => .ok (1 : ℝ)
  | .var i,   ρ => .ok (ρ i)
  | .eml a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      return Complex.exp va - (← plog? vb)

end EmlExpr

namespace EdlExpr

variable {n : Nat}

/-- Strict partial semantics for EDL. -/
noncomputable def eval? : EdlExpr n → Valuation n → Except EvalError C
  | .e,       _ => .ok (Real.exp 1 : ℝ)
  | .var i,   ρ => .ok (ρ i)
  | .edl a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      let lb ← plog? vb
      if lb = 0 then
        .error .divZero
      else
        .ok (Complex.exp va / lb)

end EdlExpr

namespace BaseExpr

variable {n : Nat}

/-- Partial evaluation for the front-end language.
    Only a representative subset is implemented; fill the rest from Table 1. -/
noncomputable def eval? : BaseExpr n → Valuation n → Except EvalError C
  | .const c, _ => .ok c.denote
  | .var i,   ρ => .ok (ρ i)
  | .un .exp e, ρ => do pure (Complex.exp (← eval? e ρ))
  | .un .log e, ρ => do plog? (← eval? e ρ)
  | .un .inv e, ρ => do recip? (← eval? e ρ)
  | .un .neg e, ρ => do pure (-(← eval? e ρ))
  | .un .half e, ρ => do pure ((← eval? e ρ) / 2)
  | .un .sqrt e, ρ => do
      let v ← eval? e ρ
      -- sqrt via principal branch: exp(log(z)/2)
      if v = 0 then .ok 0
      else .ok (Complex.exp (Complex.log v / 2))
  | .un .sqr e, ρ => do let v ← eval? e ρ; pure (v * v)
  | .un .sin e, ρ => do pure (Complex.sin (← eval? e ρ))
  | .un .cos e, ρ => do pure (Complex.cos (← eval? e ρ))
  | .un .tan e, ρ => do
      let v ← eval? e ρ
      let c := Complex.cos v
      if c = 0 then .error .divZero else .ok (Complex.sin v / c)
  | .un .sinh e, ρ => do pure (Complex.sinh (← eval? e ρ))
  | .un .cosh e, ρ => do pure (Complex.cosh (← eval? e ρ))
  | .un .tanh e, ρ => do
      let v ← eval? e ρ
      let c := Complex.cosh v
      if c = 0 then .error .divZero else .ok (Complex.sinh v / c)
  | .un .sigmoid e, ρ => do
      let v ← eval? e ρ
      let denom := 1 + Complex.exp (-v)
      if denom = 0 then .error .divZero else .ok (1 / denom)
  | .un .asin e, ρ => .error .unsupportedExtReal  -- TODO: needs Mathlib support
  | .un .acos e, ρ => .error .unsupportedExtReal
  | .un .atan e, ρ => .error .unsupportedExtReal
  | .un .asinh e, ρ => .error .unsupportedExtReal
  | .un .acosh e, ρ => .error .unsupportedExtReal
  | .un .atanh e, ρ => .error .unsupportedExtReal
  | .bin .add a b, ρ => do pure ((← eval? a ρ) + (← eval? b ρ))
  | .bin .sub a b, ρ => do pure ((← eval? a ρ) - (← eval? b ρ))
  | .bin .mul a b, ρ => do pure ((← eval? a ρ) * (← eval? b ρ))
  | .bin .div a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      if vb = 0 then .error .divZero else .ok (va / vb)
  | .bin .pow a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      if va = 0 then
        if vb = 0 then .ok 1  -- 0^0 = 1 convention
        else .ok 0
      else .ok (Complex.exp (vb * Complex.log va))
  | .bin .logBase a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      let la ← plog? va
      let lb ← plog? vb
      if la = 0 then .error .divZero else .ok (lb / la)
  | .bin .avg a b, ρ => do pure (((← eval? a ρ) + (← eval? b ρ)) / 2)
  | .bin .hypot a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      let s := va * va + vb * vb
      if s = 0 then .ok 0
      else .ok (Complex.exp (Complex.log s / 2))

end BaseExpr
