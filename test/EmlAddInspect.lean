import EmlOptimizer.EgglogFFI

/-!
# Inspect the x+y e-class and the full EML node inventory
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

def isPureEml (s : String) : Bool :=
  let nonPure : List String :=
    ["Exp ", "Log ", "Neg ", "Inv ", "Add ", "Sub ", "Mul ", "Div ",
     "Half ", "Sqr ", "Sqrt ", "NegInf", "PosInf"]
  !nonPure.any fun (node : String) => (s.splitOn node).length > 1

def main : IO Unit := do
  IO.println "Inspecting x+y e-class"
  IO.println "======================"

  let ctx ← EgglogContext.new
  let rules ← IO.FS.readFile "layers/layer2_arithmetic.egg"
  let _ ← ctx.runProgram rules

  let tuples ← ctx.numTuples
  IO.println s!"E-graph: {tuples} tuples"

  -- How many variants in x+y e-class?
  let output20 ← ctx.runProgram "(extract $target_add 20)"
  let lines20 := (output20.splitOn "\n").toArray
    |>.filter (fun l => l.trimLeft.startsWith "(")
    |>.map String.trimLeft
    |>.filter (· != "(")
    |>.filter (· != ")")
  IO.println s!"Variants in x+y e-class (up to 20): {lines20.size}"
  for line in lines20 do
    let k := countK line
    let pure := isPureEml line
    IO.println s!"  K={k} pure={pure}"

  -- How many variants in x*y e-class?
  let outputMul ← ctx.runProgram "(extract $target_mul 20)"
  let linesMul := (outputMul.splitOn "\n").toArray
    |>.filter (fun l => l.trimLeft.startsWith "(")
    |>.map String.trimLeft
    |>.filter (· != "(")
    |>.filter (· != ")")
  IO.println s!"\nVariants in x*y e-class (up to 20): {linesMul.size}"
  for line in linesMul do
    let k := countK line
    let pure := isPureEml line
    IO.println s!"  K={k} pure={pure}"

  -- Print e-graph size details
  let sizeOutput ← ctx.runProgram "(print-size)"
  IO.println s!"\nE-graph sizes:\n{sizeOutput}"

  ctx.free
