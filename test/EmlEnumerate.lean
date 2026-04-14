import EmlOptimizer.EgglogFFI

/-!
# Bottom-up EML enumeration — size check

Just enumerate, count, report. No lowering.
-/

def main : IO Unit := do
  IO.println "EML Tree Enumeration Size"

  let ctx ← EgglogContext.new
  let setup := "(datatype Expr (One :cost 1) (Var i64 :cost 1) (EML Expr Expr :cost 1))
(relation eml-node (Expr))
(function kval (Expr) i64 :merge (min old new))
(rule ((= e (One))) ((eml-node e) (set (kval e) 1)))
(rule ((= e (Var i))) ((eml-node e) (set (kval e) 1)))
(rule ((= e (EML a b)) (eml-node a) (eml-node b) (= ka (kval a)) (= kb (kval b))) ((eml-node e) (set (kval e) (+ 1 (+ ka kb)))))
(Var 0)
(Var 1)"
  let _ ← ctx.runProgram setup
  let _ ← ctx.runProgram "(run 1)"
  let t0 ← ctx.numTuples
  IO.println s!"Leaves only: {t0} tuples"

  -- K≤5
  let _ ← ctx.runProgram "(rule ((eml-node a) (eml-node b) (= ka (kval a)) (= kb (kval b)) (<= (+ 1 (+ ka kb)) 5)) ((EML a b)))"
  let _ ← ctx.runProgram "(run 3)"
  let t1 ← ctx.numTuples
  IO.println s!"K≤5: {t1} tuples"

  -- K≤7
  let _ ← ctx.runProgram "(rule ((eml-node a7) (eml-node b7) (= ka7 (kval a7)) (= kb7 (kval b7)) (<= (+ 1 (+ ka7 kb7)) 7)) ((EML a7 b7)))"
  let _ ← ctx.runProgram "(run 3)"
  let t2 ← ctx.numTuples
  IO.println s!"K≤7: {t2} tuples"

  -- K≤9
  let _ ← ctx.runProgram "(rule ((eml-node a9) (eml-node b9) (= ka9 (kval a9)) (= kb9 (kval b9)) (<= (+ 1 (+ ka9 kb9)) 9)) ((EML a9 b9)))"
  let _ ← ctx.runProgram "(run 3)"
  let t3 ← ctx.numTuples
  IO.println s!"K≤9: {t3} tuples"

  -- K≤11
  let _ ← ctx.runProgram "(rule ((eml-node a11) (eml-node b11) (= ka11 (kval a11)) (= kb11 (kval b11)) (<= (+ 1 (+ ka11 kb11)) 11)) ((EML a11 b11)))"
  let _ ← ctx.runProgram "(run 3)"
  let t4 ← ctx.numTuples
  IO.println s!"K≤11: {t4} tuples"

  ctx.free
