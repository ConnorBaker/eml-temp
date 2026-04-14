import EmlOptimizer.EgglogFFI

/-!
# Saturation and construction test

1. Does layer 2 reach a fixed point at 20 iterations?
2. What happens with more iterations?
3. What happens with explicit bottom-up EML construction?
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
  IO.println "Saturation and Construction Test"
  IO.println "================================"

  -- Test 1: Does layer 2 saturate? Run it, then run more iterations.
  IO.println "\n--- Test 1: Has layer 2 saturated? ---"
  let ctx1 ← EgglogContext.new
  let rules ← IO.FS.readFile "layers/layer2_arithmetic.egg"
  let _ ← ctx1.runProgram rules
  let t1 ← ctx1.numTuples
  let out1 ← ctx1.runProgram "(extract $target_add)"
  let k1 := countK (out1.splitOn "\n" |>.head!)
  IO.println s!"After layer 2 (20 iters): {t1} tuples, x+y K={k1}"

  -- Run 20 more iterations
  let _ ← ctx1.runProgram
    "(run-schedule (repeat 20 (seq (saturate analysis) (repeat 1 lower) (saturate simplify) (saturate analysis))))"
  let t2 ← ctx1.numTuples
  let out2 ← ctx1.runProgram "(extract $target_add)"
  let k2 := countK (out2.splitOn "\n" |>.head!)
  IO.println s!"After 20 more iters (40 total): {t2} tuples, x+y K={k2}"

  -- Run 40 more
  let _ ← ctx1.runProgram
    "(run-schedule (repeat 40 (seq (saturate analysis) (repeat 1 lower) (saturate simplify) (saturate analysis))))"
  let t3 ← ctx1.numTuples
  let out3 ← ctx1.runProgram "(extract $target_add)"
  let k3 := countK (out3.splitOn "\n" |>.head!)
  IO.println s!"After 40 more iters (80 total): {t3} tuples, x+y K={k3}"

  let saturated := t2 == t1
  let stable := k1 == k2 && k2 == k3
  IO.println s!"Saturated at 20? {saturated} (tuples unchanged: {t1}→{t2}→{t3})"
  IO.println s!"K stable? {stable}"
  ctx1.free

  -- Test 2: Bottom-up EML construction
  IO.println "\n--- Test 2: Bottom-up construction (K≤19) ---"
  let ctx2 ← EgglogContext.new
  let _ ← ctx2.runProgram rules

  -- Add enumeration rules
  let enumRules := "(function kval (Expr) i64 :merge (min old new))
(rule ((= eml_e (One))) ((set (kval eml_e) 1)) :ruleset analysis)
(rule ((= eml_e (Var eml_i))) ((set (kval eml_e) 1)) :ruleset analysis)
(rule ((= eml_e (EML eml_a eml_b)) (eml-node eml_a) (eml-node eml_b) (= ka (kval eml_a)) (= kb (kval eml_b)))
      ((set (kval eml_e) (+ 1 (+ ka kb)))) :ruleset analysis)
(ruleset enumerate)
(rule ((eml-node eml_a) (eml-node eml_b)
       (= ka (kval eml_a)) (= kb (kval eml_b))
       (<= (+ 1 (+ ka kb)) 19))
      ((EML eml_a eml_b))
      :ruleset enumerate)"
  let _ ← ctx2.runProgram enumRules
  -- Run enumeration + lowering
  let _ ← ctx2.runProgram
    "(run-schedule (repeat 5 (seq (saturate analysis) (repeat 3 enumerate) (repeat 1 lower) (saturate simplify) (saturate analysis))))"

  let t4 ← ctx2.numTuples
  let out4 ← ctx2.runProgram "(extract $target_add)"
  let k4 := countK (out4.splitOn "\n" |>.head!)
  let out4m ← ctx2.runProgram "(extract $target_mul)"
  let k4m := countK (out4m.splitOn "\n" |>.head!)

  -- Check eml-node count
  let sizeOut ← ctx2.runProgram "(print-size)"
  let emlNodeLine := (sizeOut.splitOn "\n").toArray
    |>.filter (fun l => l.contains "eml-node")
  let emlCount := emlNodeLine.getD 0 "?"

  IO.println s!"After enumeration: {t4} tuples, eml-node: {emlCount}"
  IO.println s!"x+y K={k4} (was {k1}), x*y K={k4m}"

  -- How many variants in x+y now?
  let out5 ← ctx2.runProgram "(extract $target_add 20)"
  let lines5 := (out5.splitOn "\n")
    |>.filter (fun l => l.startsWith "  (")
    |>.map (fun l => l.trim)
  IO.println s!"Variants in x+y e-class: {lines5.length}"
  for line in lines5 do
    let k := countK line
    IO.println s!"  K={k}"

  ctx2.free
