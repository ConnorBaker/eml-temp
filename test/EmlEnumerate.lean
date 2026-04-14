import EmlOptimizer.EgglogFFI

/-!
# Simplest possible enumeration test
-/

def main : IO Unit := do
  let ctx ← EgglogContext.new
  let _ ← ctx.runProgram "(datatype E (L) (N E E))
(relation member (E))
(rule ((= e (L))) ((member e)))
(rule ((= e (N a b)) (member a) (member b)) ((member e)))
(L)
(rule ((member a) (member b)) ((N a b)))"
  let _ ← ctx.runProgram "(run 1)"
  let t1 ← ctx.numTuples
  IO.println s!"After 1 iter: {t1}"
  let _ ← ctx.runProgram "(run 1)"
  let t2 ← ctx.numTuples
  IO.println s!"After 2 iter: {t2}"
  let _ ← ctx.runProgram "(run 1)"
  let t3 ← ctx.numTuples
  IO.println s!"After 3 iter: {t3}"
  let _ ← ctx.runProgram "(run 1)"
  let t4 ← ctx.numTuples
  IO.println s!"After 4 iter: {t4}"
  ctx.free
