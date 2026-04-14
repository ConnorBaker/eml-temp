/-!
# EML Optimizer — Syntax

Defines the AST types for:
- The paper's Table 1 "scientific calculator" basis (BaseExpr)
- Backend languages: EML, EDL
-/

/-- Constants in the paper's Table 1 basis. -/
inductive BaseConst
  | pi | e | i | negOne | one | two
  deriving Repr, DecidableEq, Inhabited

/-- Unary operations in the paper's Table 1 basis. -/
inductive UnaryOp
  | exp | log | inv | neg | half | sqrt | sqr | sigmoid
  | sin | cos | tan | asin | acos | atan
  | sinh | cosh | tanh | asinh | acosh | atanh
  deriving Repr, DecidableEq, Inhabited

/-- Binary operations in the paper's Table 1 basis. -/
inductive BinaryOp
  | add | sub | mul | div | logBase | pow | avg | hypot
  deriving Repr, DecidableEq, Inhabited

/-- Front-end language matching the paper's Table 1 basis. -/
inductive BaseExpr (n : Nat)
  | const : BaseConst → BaseExpr n
  | var   : Fin n → BaseExpr n
  | un    : UnaryOp → BaseExpr n → BaseExpr n
  | bin   : BinaryOp → BaseExpr n → BaseExpr n → BaseExpr n
  deriving Repr, DecidableEq, Inhabited

/-- EML backend: the paper's core operator `eml(x, y) = exp(x) - ln(y)` with terminal `1`. -/
inductive EmlExpr (n : Nat)
  | one : EmlExpr n
  | var : Fin n → EmlExpr n
  | eml : EmlExpr n → EmlExpr n → EmlExpr n
  deriving Repr, DecidableEq, Inhabited

/-- EDL backend: `edl(x, y) = exp(x) / ln(y)` with terminal `e`. -/
inductive EdlExpr (n : Nat)
  | e   : EdlExpr n
  | var : Fin n → EdlExpr n
  | edl : EdlExpr n → EdlExpr n → EdlExpr n
  deriving Repr, DecidableEq, Inhabited

namespace EmlExpr

variable {n : Nat}

/-- RPN token count — the paper's `K` metric. -/
def rpnLen : EmlExpr n → Nat
  | .one       => 1
  | .var _     => 1
  | .eml a b   => a.rpnLen + b.rpnLen + 1

end EmlExpr

namespace EdlExpr

variable {n : Nat}

/-- RPN token count for EDL. -/
def rpnLen : EdlExpr n → Nat
  | .e         => 1
  | .var _     => 1
  | .edl a b   => a.rpnLen + b.rpnLen + 1

end EdlExpr
