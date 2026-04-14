import EmlOptimizer.EgglogFFI

/-!
# Long run test: track K(x+y) and K(x*y) across many iterations

Runs layer 2, then keeps running more iterations, reporting K and
tuple count at each checkpoint. Does K ever drop below 25/31?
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

def main : IO Unit := do
  IO.println "Long Run: tracking K(x+y) and K(x*y) across iterations"
  IO.println "======================================================="

  let ctx ← EgglogContext.new
  let rules ← IO.FS.readFile "layers/layer2_arithmetic.egg"
  let _ ← ctx.runProgram rules

  -- Layer 2 did 20 iterations. Report initial state.
  let step := "(run-schedule (repeat 10 (seq (saturate analysis) (repeat 1 lower) (saturate simplify) (saturate analysis))))"

  let mut totalIters := (20 : Nat)
  IO.println s!"Iters\tTuples\tK(x+y)\tK(x*y)"
  IO.println (String.mk (List.replicate 40 '-'))

  for _ in List.range 20 do  -- 20 checkpoints × 10 iters = 200 more iterations
    let outAdd ← ctx.runProgram "(extract $target_add)"
    let outMul ← ctx.runProgram "(extract $target_mul)"
    let tuples ← ctx.numTuples
    let kAdd := countK (outAdd.splitOn "\n" |>.head!)
    let kMul := countK (outMul.splitOn "\n" |>.head!)
    IO.println s!"{totalIters}\t{tuples}\t{kAdd}\t{kMul}"

    -- Run 10 more iterations
    let _ ← ctx.runProgram step
    totalIters := totalIters + 10

  -- Final extraction
  let outAdd ← ctx.runProgram "(extract $target_add)"
  let outMul ← ctx.runProgram "(extract $target_mul)"
  let tuples ← ctx.numTuples
  let kAdd := countK (outAdd.splitOn "\n" |>.head!)
  let kMul := countK (outMul.splitOn "\n" |>.head!)
  IO.println s!"{totalIters}\t{tuples}\t{kAdd}\t{kMul}"

  ctx.free
