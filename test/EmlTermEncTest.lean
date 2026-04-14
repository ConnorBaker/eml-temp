import EmlOptimizer.EgglogFFI

/-!
# Test: term encoding with a minimal program (no BigRat)

Tests whether term encoding works for the core EML rules without
the im-pi-coeff analysis that requires BigRat.
-/

def countK (s : String) : Nat :=
  let tokens := s.splitOn " "
  let rec go : List String → Nat → Nat
    | [], acc => acc
    | t :: ts, acc =>
      let t' := t.replace "(" "" |>.replace ")" ""
      let inc := if t' == "One" || t' == "EML" || t'.startsWith "Var"
                 then 1 else 0
      go ts (acc + inc)
  go tokens 0

/-- Minimal EML program without BigRat. -/
def minimalProgram : String :=
"(datatype Expr
  (One :cost 1)
  (Var i64 :cost 1)
  (Exp Expr :cost 10000)
  (Log Expr :cost 10000)
  (Neg Expr :cost 10000)
  (Add Expr Expr :cost 10000)
  (Sub Expr Expr :cost 10000)
  (EML Expr Expr :cost 1))

(constructor NegInf () Expr :unextractable)
(constructor PosInf () Expr :unextractable)

(ruleset analysis)
(ruleset lower)
(ruleset simplify)

(let $Zero (Sub (One) (One)))
(union (Log (One)) $Zero)
(union (EML (One) $Zero) (PosInf))
(union (EML (One) (PosInf)) (NegInf))

(rewrite (Sub a a) $Zero :ruleset simplify)
(rewrite (Log $Zero) (NegInf) :ruleset simplify)
(rewrite (Exp (NegInf)) $Zero :ruleset simplify)
(rewrite (Sub a (NegInf)) (PosInf) :ruleset simplify)
(rewrite (Sub a (PosInf)) (NegInf) :ruleset simplify)
(rewrite (Neg (NegInf)) (PosInf) :ruleset simplify)
(rewrite (Neg (PosInf)) (NegInf) :ruleset simplify)

(relation positive (Expr))
(relation principal-strip (Expr))

(rule ((= e (One))) ((positive e)) :ruleset analysis)
(rule ((positive e)) ((principal-strip e)) :ruleset analysis)
(rule ((= e (Exp x)) (positive x)) ((positive e)) :ruleset analysis)
(rule ((= e (Log z))) ((principal-strip e)) :ruleset analysis)

(rewrite (Sub (Exp a) (Log b)) (EML a b) :ruleset lower)
(rewrite (Exp x) (EML x (One)) :ruleset lower)
(rewrite (Log x) (EML (One) (EML (EML (One) x) (One))) :ruleset lower)
(rewrite (Exp (Log x)) x :when ((!= x $Zero)) :ruleset simplify)
(rewrite (Log (Exp x)) x :when ((principal-strip x)) :ruleset simplify)

(rewrite (Sub a b) (EML (Log a) (Exp b)) :when ((principal-strip b)) :ruleset lower)
(rewrite (Neg x) (Sub $Zero x) :ruleset lower)
(rewrite (Add a b) (Sub a (Neg b)) :ruleset lower)
(rewrite (Neg (Neg x)) x :ruleset simplify)
(rewrite (Add a $Zero) a :ruleset simplify)
(rewrite (Sub a $Zero) a :ruleset simplify)
(rewrite (Exp $Zero) (One) :ruleset simplify)

(positive (Var 0))
(positive (Var 1))

(let $target_sub (Sub (Var 0) (Var 1)))
(let $target_neg (Neg (Var 0)))
(let $target_add (Add (Var 0) (Var 1)))

(run-schedule (repeat 20
  (seq (saturate analysis)
       (repeat 1 lower)
       (saturate simplify)
       (saturate analysis))))

(extract $target_sub)
(extract $target_neg)
(extract $target_add)
"

def main : IO Unit := do
  IO.println "Term Encoding Test (no BigRat)"
  IO.println "=============================="

  let configs := #[
    ("default",        (0 : UInt32), (0 : UInt32), (1 : UInt32)),
    ("term-encoding",  (1 : UInt32), (0 : UInt32), (1 : UInt32)),
    ("proofs",         (0 : UInt32), (1 : UInt32), (1 : UInt32))
  ]

  for (name, te, pr, sn) in configs do
    IO.print s!"  {name}... "
    try
      let ctx ← EgglogContext.newConfigured te pr sn
      let output ← ctx.runProgram minimalProgram
      let tuples ← ctx.numTuples
      ctx.free
      let lines := (output.splitOn "\n").toArray |>.filter (· != "")
      let names := #["x-y", "-x", "x+y"]
      for i in [:lines.size.min names.size] do
        if h₁ : i < lines.size then
          if h₂ : i < names.size then
            IO.print s!"{names[i]}=K{countK lines[i]} "
      IO.println s!"({tuples} tuples)"
    catch e =>
      IO.println s!"ERROR: {e}"
