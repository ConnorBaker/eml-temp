# Formalizing and optimizing EML/EDL with Lean + egglog

## Scope

This note is a concrete implementation plan for turning the paper’s result into:

1. a **reproducible baseline**,
2. an **egglog optimizer / enumerator / extractor** for EML-like backends,
3. a **Lean certification layer** for soundness under explicit side conditions,
4. and, later, an **outer synthesis loop** for new candidate Sheffer operators.

The main point is to separate three jobs that the paper itself also keeps distinct:

- **discovery** of candidate identities,
- **verification** of those identities,
- **optimization** of equivalent expressions.

Egglog is strongest at the third job, useful for parts of the second, and only one component of the first.

---

## Findings from the paper that matter for an implementation

### 1. The paper’s claim is constructive, but relative to a concrete basis

The paper fixes a 36-primitive “scientific calculator” basis:

- constants / variables: `π, e, i, -1, 1, 2, x, y`
- unary functions: `exp, ln, inv, half, minus, sqrt, sqr, σ, sin, cos, tan, arcsin, arccos, arctan, sinh, cosh, tanh, arsinh, arcosh, artanh`
- binary operators: `+, -, ×, /, log, pow, avg, hypot`

So the completeness claim is not “all imaginable special functions”, but “everything generated from this fixed basis”. That is a good target for a first formalization.

### 2. The main operator is explicit

The core operator is

- `eml(x, y) = exp(x) - ln(y)` with terminal constant `1`

The paper also gives two close variants:

- `edl(x, y) = exp(x) / ln(y)` with terminal constant `e`
- `-eml(y, x) = ln(x) - exp(y)` with terminal constant `-∞`

This already suggests three backend DSLs:

- `EML`
- `EDL`
- `NegEML`

with a shared semantic front-end.

### 3. The reduction is staged, not one-shot

The paper’s progressive reduction chain is:

| System | Constants | Unary | Binary | Count |
|---|---:|---|---|---:|
| Base-36 | Table 1 | Table 1 | Table 1 | 36 |
| Wolfram core | `π, e, i` | `ln` | `+, ×, ^` | 7 |
| Calc 3 | none | `exp, ln, -x, 1/x` | `+` | 6 |
| Calc 2 | none | `exp, ln` | `-` | 4 |
| Calc 1 | `e` or `π` | none | `x^y, log_x y` | 4 |
| Calc 0 | none | `exp` | `log_x y` | 3 |
| EML | `1` | none | `eml(x,y)` | 3 |

This matters for egglog design: a staged lowering schedule is closer to the paper than a single flat rewrite soup.

### 4. The search procedure is bootstrapped

The paper’s verification / reconstruction loop is essentially:

1. start from `S₀ = {1, eml}`
2. keep a set `C₀` of target primitives to reconstruct
3. search for one target using only `Sᵢ`
4. once found, move it into `Sᵢ₊₁`
5. repeat until `Cᵢ = ∅`

That is exactly how the first implementation should be organized:

- not “prove everything at once”,
- but “grow a witness library incrementally”.

### 5. A few explicit witnesses are already enough to bootstrap a first prototype

The paper states explicitly:

- `e = eml(1, 1)`
- `exp(x) = eml(x, 1)`
- `ln(z) = eml(1, eml(eml(1, z), 1))`

For `ln`, the paper also notes an implementation caveat: against the standard principal-branch complex logarithm, this simplest witness needs branch handling / sign correction on parts of the real axis. So it should not be turned into an unconditional global complex rewrite.

It also gives the RPN encoding of the logarithm witness:

- `1, 1, x, eml, 1, eml, eml`
- or `11xE1EE`

Those are enough to build a first end-to-end Lean/egglog prototype before importing the full witness library from the supplement or repository outputs.

### 6. The compiler is not shortest; this is the main immediate opening for egglog

The paper’s Table 4 shows large gaps between the prototype compiler and shortest known EML forms. Representative examples:

| Target | Compiler `K` | Direct search `K` |
|---|---:|---:|
| `-x` | 57 | 15 |
| `1/x` | 65 | 15 |
| `x - y` | 83 | 11 |
| `x + y` | 27 | 19 |
| `x × y` | 41 | 17 |
| `x / y` | 105 | 17 |
| `log_x y` | 117 | 29 |

This is the strongest immediate justification for an egglog superoptimizer.

### 7. The implementation semantics are delicate

The paper is explicit that:

- internal computation often needs the **complex** domain,
- branch choices for `log` matter,
- some shortest formulas rely on **extended-real / IEEE special-value behavior**,
- and a naive Lean formalization fails because Lean totalizes `Complex.log 0 = 0`.

So a sound formalization should not use naive total `Complex.log` as the only semantics. It should separate:

- **strict mathematical semantics** (partial, branch-aware)
- **runtime / engineering semantics** (possibly IEEE / extended-real aware)

### 8. Symbolic-regression and “master formula” are an extension point, not the first milestone

The paper’s univariate level-`n` master formula has `5 × 2^n - 6` parameters. That is interesting for a later hybrid system:

- optimize / snap a learned EML tree,
- then normalize and extract with egglog,
- then certify with Lean.

But it is not the first thing to reproduce.

---

## What to reproduce first

### Recommendation

The first milestone should be **paper reproduction + small egglog superoptimizer**, not “discover a new operator”.

### First milestone, precisely

#### Step A. Reproduce the paper’s baseline outside egglog

Re-run the paper’s existing completeness pipeline from the repository:

```mathematica
Import["SymbolicRegression.m"]
EML[x_, y_] := Exp[x] - Log[y]
VerifyBaseSet[{1}, {}, {EML}]
```

and confirm the paper’s stated baseline:

- it reconstructs the Table 1 basis,
- `ln` compiles to the paper’s equation (5),
- `e = eml(1,1)`,
- and the repository’s Rust path (`rust_verify`) gives the same answers faster.

This establishes a source-of-truth witness library before any egglog work.

#### Step B. Reproduce a small certified benchmark slice in Lean and egglog

Use a narrow benchmark slice drawn from Table 4:

- constants: `1`, `e`
- functions: `exp(x)`, `ln(x)`, `-x`, `1/x`
- operators: `x - y`, `x + y`, `x × y`, `x / y`

The first sub-slice can be even smaller:

- `e`
- `exp(x)`
- `ln(x)`

because all three have explicit formulas in the paper itself.

#### Step C. Compare extraction against the paper’s compiler output

The first egglog success criterion should be:

- the optimizer accepts a semantic expression such as `ln(x)` or `x / y`,
- saturates under a witness library,
- and extracts the lowest-cost EML form under a cost model aligned with paper `K`.

For the first milestone, matching the paper on `e`, `exp(x)`, and `ln(x)` is enough. Improving on the compiler for `-x`, `1/x`, `x-y`, `x*y`, etc. is the next subgoal.

### Why this is the right first step

Because it isolates the hardest issue:

- **Are the semantics and rule guards sound?**

If that works for the explicit paper formulas, the rest becomes a data-engineering problem: importing the remaining witness library.

---

## Suggested implementation plan

## Phase 0 — Source-of-truth witness extraction

### Goal

Create a machine-readable witness database.

### Deliverables

- `witnesses.json` or `witnesses.toml`
- one row per primitive reconstruction
- every row annotated with:
  - source system (`Calc3`, `Calc2`, `Calc1`, `Calc0`, `EML`, `EDL`)
  - arity
  - formula
  - paper / repository provenance
  - side conditions
  - whether it uses extended-real behavior
  - proof status (`paper-explicit`, `supplement`, `repo-output`, `lean-certified`)

### Suggested schema

```json
{
  "name": "ln",
  "arity": 1,
  "backend": "EML",
  "lhs": "Log(x0)",
  "rhs": "EML(One, EML(EML(One, x0), One))",
  "preconditions": ["log_branch_ok(x0)"],
  "uses_extended_reals": false,
  "source": "paper-eq-5",
  "status": "paper-explicit"
}
```

### Why this phase exists

Do not hard-code dozens of witness rules by hand directly into egglog or Lean. Treat the paper’s discovery chain as **data**.

---

## Phase 1 — Lean formalization of syntax and partial semantics

### Goal

Define:

- syntax for the base scientific-calculator language,
- syntax for `Calc3`, `Calc2`, `Calc1`, `Calc0`, `EML`, `EDL`,
- partial semantics with explicit domain failures,
- a notion of certified witness.

### Design choice

Use **partial semantics** in Lean:

- `Except EvalError ℂ`
- not raw total `Complex → Complex`

This avoids baking Lean’s `Complex.log 0 = 0` into the meaning of the object language.

### Mathematical split

Use two semantics layers:

1. `evalStrict?` — partial complex semantics, used for proofs
2. `evalRuntime?` — optional engineering semantics, used for IEEE / extended-real experiments

For the first milestone, only `evalStrict?` is necessary.

---

## Phase 2 — Egglog MVP as a superoptimizer

### Goal

Take a semantic expression and extract a lowest-cost EML term.

### MVP design

Use a **single-sort encoding first**, because it is much quicker to get running:

- one datatype `Expr`
- semantic nodes (`Exp`, `Log`, `Add`, `Mul`, ...)
- backend nodes (`EML`, `EDL`)
- explicit witness rewrites from semantic nodes into backend nodes

Then migrate to a cleaner **multi-sort encoding**:

- `SemExpr`
- `Calc3Expr`
- `Calc2Expr`
- `Calc1Expr`
- `Calc0Expr`
- `EmlExpr`
- `EdlExpr`

with interpretation / lowering functions.

### Important rule-engineering principle

Do **not** add unsound “normal” complex rewrites globally.

Examples:

- `Exp(Log(x)) -> x` is sound only when `x ≠ 0`
- `Log(Exp(x)) -> x` is **not** globally sound on complex numbers
- many “obvious” identities only hold on guarded domains or under branch restrictions

So egglog needs analyses and guarded rewrites, not only unconditional algebraic rules.

---

## Phase 3 — Analyses and cost models in egglog

### Required analyses

At minimum:

- `non-zero(e)`
- `real-valued(e)`
- `principal-strip(e)` or a weaker branch-safety approximation
- `uses-ext-real(e)`
- `overflow-risk(e)`

For the first milestone, `non-zero` is enough to support safe rules involving `Exp(Log(x))`.

### Cost model

The paper’s `K` is effectively an RPN token count for the pure backend expression, not ordinary host-AST size.

So the extraction cost should be customized to something like:

```text
cost(e) =
  α * paper_K(e)
+ β * depth(e)
+ γ * ext_real_penalty(e)
+ δ * overflow_risk(e)
+ ε * branch_risk(e)
```

For the first milestone:

- `paper_K`: exact
- `depth`: optional tie-breaker
- `ext_real_penalty`: 0 / big constant
- `overflow_risk`: coarse heuristic

### Practical note

If paper `K` is the target metric, do not rely on default AST size when the representation uses payload-carrying constructors like `Var String`, because that can distort the cost. Use a dedicated cost model.

---

## Phase 4 — Certification loop

### Goal

Connect egglog extraction back to Lean.

### Workflow

1. parse a semantic target
2. saturate in egglog
3. extract best EML / EDL candidate(s)
4. translate the candidate back into Lean syntax
5. discharge a soundness theorem against the source expression under the required side conditions

### Why this matters

The paper’s search uses numerical sieving followed by separate verification. The same split should be preserved here:

- egglog can propose / optimize
- Lean should certify

---

## Phase 5 — Full coverage of Table 1

Once the small benchmark slice is working:

1. import the full witness library from the supplement / repository outputs
2. certify each witness in Lean
3. expose a full translator from Table 1 expressions to `EML`
4. rerun Table 4 automatically
5. compare:
   - paper compiler
   - direct search values from the paper
   - egglog extraction

The main near-term success criterion is:

- **egglog matches or beats the prototype compiler on most Table 4 entries**.

---

## Phase 6 — Extensions

### 6.1 Multiple backends

Add:

- `EDL`
- `NegEML`
- later the paper’s ternary candidate

Then extraction can choose the cheapest backend among several equivalent backends.

### 6.2 Outer synthesis loop for genuinely new operators

Egglog alone will not discover a new primitive operator from nothing. For that, use an outer loop:

1. enumerate / sample operator families
2. perform numeric filtering / sieving
3. instantiate each surviving candidate as a backend
4. use egglog to test reachability and extract short witnesses
5. certify survivors in Lean

That is the right place for “find new operators not yet covered”.

### 6.3 Symbolic-regression integration

Later, the paper’s “master formula” can be integrated as:

- train / optimize an EML tree,
- snap parameters to symbolic choices,
- simplify and optimize with egglog,
- certify with Lean.

---

## Draft Lean types

The code below is intentionally a **template**, not a full file. It is designed to make the semantic split explicit and to keep witness theorems local and auditable.

```lean
import Mathlib

open Complex

abbrev C := Complex ℝ
abbrev Valuation (n : Nat) := Fin n → C
abbrev SideCond (n : Nat) := Valuation n → Prop

inductive EvalError
  | logZero
  | divZero
  | branchMismatch
  | unsupportedExtReal
  deriving Repr, DecidableEq

/-- Principal-branch logarithm, but partial at zero. -/
def plog? (z : C) : Except EvalError C :=
  if h : z = 0 then
    .error .logZero
  else
    .ok (Complex.log z)

/-- Partial reciprocal. -/
def recip? (z : C) : Except EvalError C :=
  if h : z = 0 then
    .error .divZero
  else
    .ok z⁻¹

inductive BaseConst
  | pi | e | i | negOne | one | two
  deriving Repr, DecidableEq

inductive UnaryOp
  | exp | log | inv | neg | half | sqrt | sqr | sigmoid
  | sin | cos | tan | asin | acos | atan
  | sinh | cosh | tanh | asinh | acosh | atanh
  deriving Repr, DecidableEq

inductive BinaryOp
  | add | sub | mul | div | logBase | pow | avg | hypot
  deriving Repr, DecidableEq

/-- Front-end language matching the paper's Table 1 basis (modulo obvious notation). -/
inductive BaseExpr (n : Nat)
  | const : BaseConst → BaseExpr n
  | var   : Fin n → BaseExpr n
  | un    : UnaryOp → BaseExpr n → BaseExpr n
  | bin   : BinaryOp → BaseExpr n → BaseExpr n → BaseExpr n
  deriving Repr, DecidableEq

/-- Calc 3: exp, log, neg, inv, add. -/
inductive Calc3Expr (n : Nat)
  | var : Fin n → Calc3Expr n
  | exp : Calc3Expr n → Calc3Expr n
  | log : Calc3Expr n → Calc3Expr n
  | neg : Calc3Expr n → Calc3Expr n
  | inv : Calc3Expr n → Calc3Expr n
  | add : Calc3Expr n → Calc3Expr n → Calc3Expr n
  deriving Repr, DecidableEq

/-- Calc 2: exp, log, sub. -/
inductive Calc2Expr (n : Nat)
  | var : Fin n → Calc2Expr n
  | exp : Calc2Expr n → Calc2Expr n
  | log : Calc2Expr n → Calc2Expr n
  | sub : Calc2Expr n → Calc2Expr n → Calc2Expr n
  deriving Repr, DecidableEq

inductive Calc1Const
  | e | pi
  deriving Repr, DecidableEq

/-- Calc 1: constant + pow/log-base. -/
inductive Calc1Expr (n : Nat)
  | const : Calc1Const → Calc1Expr n
  | var   : Fin n → Calc1Expr n
  | pow   : Calc1Expr n → Calc1Expr n → Calc1Expr n
  | logb  : Calc1Expr n → Calc1Expr n → Calc1Expr n
  deriving Repr, DecidableEq

/-- Calc 0: exp + log-base only. -/
inductive Calc0Expr (n : Nat)
  | var  : Fin n → Calc0Expr n
  | exp  : Calc0Expr n → Calc0Expr n
  | logb : Calc0Expr n → Calc0Expr n → Calc0Expr n
  deriving Repr, DecidableEq

/-- EML backend. -/
inductive EmlExpr (n : Nat)
  | one : EmlExpr n
  | var : Fin n → EmlExpr n
  | eml : EmlExpr n → EmlExpr n → EmlExpr n
  deriving Repr, DecidableEq

/-- EDL backend. -/
inductive EdlExpr (n : Nat)
  | e   : EdlExpr n
  | var : Fin n → EdlExpr n
  | edl : EdlExpr n → EdlExpr n → EdlExpr n
  deriving Repr, DecidableEq

namespace BaseConst

def denote : BaseConst → C
  | .pi     => Complex.ofReal Real.pi
  | .e      => Complex.ofReal (Real.exp 1)
  | .i      => Complex.I
  | .negOne => Complex.ofReal (-1)
  | .one    => Complex.ofReal 1
  | .two    => Complex.ofReal 2

end BaseConst

namespace EmlExpr

def rpnLen : EmlExpr n → Nat
  | .one       => 1
  | .var _     => 1
  | .eml a b   => a.rpnLen + b.rpnLen + 1

/-- Strict partial semantics for EML. -/
def eval? : EmlExpr n → Valuation n → Except EvalError C
  | .one,   _ => .ok (Complex.ofReal 1)
  | .var i, ρ => .ok (ρ i)
  | .eml a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      return Complex.exp va - (← plog? vb)

end EmlExpr

namespace EdlExpr

def eval? : EdlExpr n → Valuation n → Except EvalError C
  | .e,     _ => .ok (Complex.ofReal (Real.exp 1))
  | .var i, ρ => .ok (ρ i)
  | .edl a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      let lb ← plog? vb
      if h : lb = 0 then
        .error .divZero
      else
        .ok (Complex.exp va / lb)

end EdlExpr

/-- Only a representative subset is implemented here; fill the rest from Table 1. -/
namespace BaseExpr

def eval? : BaseExpr n → Valuation n → Except EvalError C
  | .const c, _ => .ok c.denote
  | .var i,   ρ => .ok (ρ i)
  | .un .exp e, ρ => do
      let v ← eval? e ρ
      pure (Complex.exp v)
  | .un .log e, ρ => do
      let v ← eval? e ρ
      plog? v
  | .un .inv e, ρ => do
      let v ← eval? e ρ
      recip? v
  | .un .neg e, ρ => do
      let v ← eval? e ρ
      pure (-v)
  | .bin .add a b, ρ => do
      pure ((← eval? a ρ) + (← eval? b ρ))
  | .bin .sub a b, ρ => do
      pure ((← eval? a ρ) - (← eval? b ρ))
  | .bin .mul a b, ρ => do
      pure ((← eval? a ρ) * (← eval? b ρ))
  | .bin .div a b, ρ => do
      let va ← eval? a ρ
      let vb ← eval? b ρ
      if h : vb = 0 then .error .divZero else .ok (va / vb)
  | e, _ => .error .unsupportedExtReal

end BaseExpr

/-- A certified translation witness from the front-end language to EML. -/
structure EmlWitness (n : Nat) where
  name  : String
  lhs   : BaseExpr n
  rhs   : EmlExpr n
  pre   : SideCond n := fun _ => True
  sound : ∀ ρ, pre ρ → BaseExpr.eval? lhs ρ = EmlExpr.eval? rhs ρ

namespace WitnessExamples

open BaseExpr EmlExpr

/-- exp(x) = eml(x,1) -/
def expW : EmlWitness 1 where
  name := "exp"
  lhs  := .un .exp (.var 0)
  rhs  := .eml (.var 0) .one
  sound := by
    intro ρ _
    simp [BaseExpr.eval?, EmlExpr.eval?, plog?]

/-- ln(x) = eml(1, eml(eml(1,x),1)), under an explicit branch/domain predicate. -/
def logW : EmlWitness 1 where
  name := "log"
  lhs  := .un .log (.var 0)
  rhs  := .eml .one (.eml (.eml .one (.var 0)) .one)
  pre  := fun ρ => True  -- replace with the chosen branch/domain predicate
  sound := by
    intro ρ hbranch
    -- Important: the paper explicitly notes that this witness needs branch handling
    -- when compared to the standard principal-branch complex logarithm.
    -- So the actual theorem here should be proved against whichever semantic choice
    -- you adopt:
    --   * raw principal-branch complex log, with a sufficiently strong branch predicate, or
    --   * the paper's branch-adjusted / sign-corrected compiler semantics on the real axis.
    sorry

end WitnessExamples
```

### Notes on the Lean design

1. `SideCond` is a first-class parameter of each witness. This is important because many equalities are not global.
2. `EmlExpr.rpnLen` is included because the paper’s `K` metric is an RPN/token metric.
3. The placeholder `unsupportedExtReal` is intentional: shortest formulas that rely on `log 0 = -∞` or similar behavior should be treated separately from strict mathematical proofs.
4. The `logW` theorem needs an explicit branch/domain predicate. The paper itself points out that the simplest `ln` witness is not an unconditional principal-branch complex identity on the whole real axis.
5. Keep the `ln` witness theorem local and explicit; do not hide the branch choice inside a giant trusted evaluator.

---

## Draft egglog template and rules

The safest way to bootstrap is a **single-sort MVP**. It is less elegant than a multi-sort encoding, but much easier to get running. Once it works, split it by language.

### Design rules

- Keep semantic nodes and backend nodes in the same e-graph for the MVP.
- Use **rulesets** to separate analyses from lowering and backend cleanups.
- Use guarded rewrites for anything involving `log`, division, or branch-sensitive equalities.
- Use a custom cost model that approximates paper `K` rather than raw host AST size.

### Single-sort MVP

```lisp
; eml_mvp.egg
; Single-sort prototype: fast to bootstrap.
; Production version should split semantic and backend sorts.

(with-dynamic-cost
  (datatype Expr
    ; backend terminals / variables
    (One)
    (EConst)
    (Var i64)

    ; semantic front-end nodes
    (Exp Expr :cost 20)
    (Log Expr :cost 20)
    (Neg Expr :cost 20)
    (Inv Expr :cost 20)
    (Add Expr Expr :cost 50)
    (Sub Expr Expr :cost 50)
    (Mul Expr Expr :cost 70)
    (Div Expr Expr :cost 90)
    (Pow Expr Expr :cost 120)

    ; backend nodes
    (EML Expr Expr)
    (EDL Expr Expr)
  )
)

(ruleset analysis)
(ruleset lower)
(ruleset cleanup)

; ---------- analyses ----------

(relation non-zero (Expr))
(relation real-valued (Expr))
(relation principal-strip (Expr))
(relation eml-log-compatible (Expr))
(relation ext-real-ok (Expr))

(function overflow-risk (Expr) i64 :merge (max old new))

(with-ruleset analysis
  ; seed costs approximating paper K on backend nodes
  (rule ((One))      ((set-cost One 1)
                      (set (overflow-risk One) 0)
                      (non-zero One)
                      (real-valued One)
                      (principal-strip One)
                      (eml-log-compatible One)
                      (ext-real-ok One)))

  (rule ((EConst))   ((set-cost EConst 1)
                      (set (overflow-risk EConst) 0)
                      (non-zero EConst)
                      (real-valued EConst)
                      (principal-strip EConst)
                      (eml-log-compatible EConst)
                      (ext-real-ok EConst)))

  (rule ((Var i))    ((set-cost (Var i) 1)
                      (set (overflow-risk (Var i)) 0)))

  ; backend node cost = 1 token, plus separate risk accounting from children
  (rule ((EML a b))  ((set-cost (EML a b) 1)))
  (rule ((EDL a b))  ((set-cost (EDL a b) 1)))

  ; trivial semantic facts
  (rule ((= e (Exp x))) ((non-zero e)))
  (rule ((non-zero x) (= e (Inv x))) ((non-zero e)))
  (rule ((non-zero a) (non-zero b) (= e (Mul a b))) ((non-zero e)))

  ; coarse risk accumulation
  (rule ((= e (Exp x)) (= rx (overflow-risk x)))
        ((set (overflow-risk e) (+ 10 rx))))

  (rule ((= e (EML a b))
         (= ra (overflow-risk a))
         (= rb (overflow-risk b)))
        ((set (overflow-risk e) (+ 1 (+ ra rb)))))
)

; ---------- explicit paper witnesses ----------

(with-ruleset lower
  ; e = eml(1,1)
  (rewrite EConst (EML One One))

  ; exp(x) = eml(x,1)
  (rewrite (Exp x) (EML x One))

  ; log(x) = eml(1, eml(eml(1,x),1))
  ; WARNING: the paper notes that this simplest witness is branch-sensitive.
  ; Do not guard only by (non-zero x); use a stronger predicate tied to your chosen semantics.
  (rewrite (Log x)
           (EML One (EML (EML One x) One))
           :when ((eml-log-compatible x)))
)

; ---------- safe cleanup rules ----------

(with-ruleset cleanup
  ; safe only under guards
  (rewrite (Exp (Log x)) x :when ((non-zero x)))
  (rewrite (Div x x) One :when ((non-zero x)))

  ; DO NOT add (rewrite (Log (Exp x)) x) globally.
  ; It is branch-sensitive and unsound on all of C.
)

; ---------- examples ----------

(let x0 (Var 0))
(let target1 (Log x0))
(let target2 (Exp x0))

(run lower 5)
(run analysis 5)
(run cleanup 10)
(run analysis 5)

(extract target1)
(extract target1 5)
(extract target2)
```

### Production architecture after the MVP

The production version should use separate datatypes and explicit lowering paths:

- `SemExpr`
- `Calc3Expr`
- `Calc2Expr`
- `Calc1Expr`
- `Calc0Expr`
- `EmlExpr`
- `EdlExpr`

and rulesets such as:

- `canonicalize`
- `analysis`
- `lower_calc3`
- `lower_calc2`
- `lower_calc1`
- `lower_calc0`
- `lower_eml`
- `lower_edl`
- `backend_cleanup`

This allows you to mirror the paper’s staged bootstrapping instead of skipping directly from the front-end language to pure EML.

---

## Rule-writing guidance

### Rules that should be explicit data, not handwritten theorems baked into code

Every witness from the supplement / repository should live in a declarative table, not as ad hoc code.

Examples:

- `exp(x)` witness
- `log(x)` witness
- `-x` witness
- `1/x` witness
- `x+y` witness
- `x-y` witness
- `x*y` witness
- `x/y` witness

This lets you:

- generate Lean theorem stubs,
- generate egglog rewrite rules,
- track side conditions centrally,
- rerun extraction automatically when the cost model changes.

### Rules that should stay semantic / guarded

Examples:

- `Exp(Log(x)) -> x` guarded by `non-zero(x)` when `Log` denotes principal-branch complex log
- `Div(x,x) -> 1` guarded by `non-zero(x)`
- the paper's explicit `ln` witness guarded by a branch/domain predicate aligned with the chosen compiler semantics
- `Log(Exp(x)) -> x` guarded by a branch predicate such as `principal-strip(x)`

### Rules that should not exist unconditionally

Avoid adding global complex equalities that are only valid on real subdomains or on the principal strip.

That is the single easiest way to make the whole system unsound.

---

## How to compare egglog extraction with the paper

Use two objective functions.

### Objective A — paper-style complexity

Replicate Table 4 using the paper’s notion of `K`.

That means:

- terminal symbol costs are explicit,
- each backend node counts once,
- payload strings / host AST details do not affect cost.

### Objective B — engineering cost

Use a second extractor objective for practical execution:

- overflow risk
- use of extended-real behavior
- depth
- maybe backend choice (`EML` vs `EDL`)

This is likely to produce different “best” terms than the shortest pure `K`-objective. Both are useful.

---

## Recommended first benchmark slice

This is the subset I would use for the first serious egglog benchmark.

| Target | Why it matters | Paper compiler `K` | Direct search `K` |
|---|---|---:|---:|
| `e` | first bootstrap witness | 3 | 3 |
| `exp(x)` | explicit paper witness | 3 | 3 |
| `ln(x)` | explicit paper witness | 7 | 7 |
| `-x` | large optimization gap | 57 | 15 |
| `1/x` | large optimization gap | 65 | 15 |
| `x - y` | very large optimization gap | 83 | 11 |
| `x + y` | moderate gap | 27 | 19 |
| `x × y` | large gap | 41 | 17 |
| `x / y` | very large gap | 105 | 17 |

### Expected outcome

- the first three should be matched immediately,
- the remaining six should become reachable as soon as the witness table is imported,
- egglog should then be able to recover the same or shorter representatives than the prototype compiler, depending on rule coverage and cost modeling.

---

## Main risks and open issues

### 1. The supplement is needed for full witness coverage

The paper itself gives only a few witnesses explicitly. For full coverage of Table 1 you will want the supplement or repository outputs.

### 2. Strict semantics and runtime semantics should not be conflated

Some shortest forms rely on `log 0 = -∞` and `exp(-∞)=0` style behavior. Those belong in a runtime / engineering model, not in the core mathematical proof layer.

### 3. `Log(Exp(x))` is the trap

A large fraction of tempting rewrites become wrong because of the principal branch.

### 4. Egglog does not replace certification

Numerical or rewrite-based equivalence should still feed into a proof layer for anything you want to trust.

### 5. Discovering a new operator is an outer-loop problem

Egglog is excellent for equivalence saturation and extraction. It is not, by itself, the whole discovery algorithm for new primitives.

---

## Concrete next actions

1. Run the repository baseline and save witness outputs in a machine-readable format.
2. Implement the Lean partial semantics and prove the `exp` witness.
3. Add the `ln` witness with an explicit side-condition theorem stub.
4. Bring the same witnesses into egglog and verify extraction for `exp` and `ln`.
5. Import enough additional witnesses to cover `-x`, `1/x`, `x-y`, `x+y`, `x*y`, `x/y`.
6. Recreate the relevant rows of Table 4 automatically.

If those six actions work, the project is on solid ground.

---

## References

### Paper and code

- Paper HTML: https://arxiv.org/html/2603.21852v2
- Paper PDF: https://arxiv.org/pdf/2603.21852
- Repository: https://github.com/VA00/SymbolicRegressionPackage

### Egglog documentation

- Tutorial index: https://egraphs-good.github.io/egglog-tutorial/01-basics.html
- Analysis tutorial: https://egraphs-good.github.io/egglog-tutorial/03-analysis.html
- Scheduling tutorial: https://egraphs-good.github.io/egglog-tutorial/04-scheduling.html
- Cost / extraction tutorial: https://egraphs-good.github.io/egglog-tutorial/05-cost-model-and-extraction.html
- Rust docs: https://egraphs-good.github.io/egglog/docs/egglog/

