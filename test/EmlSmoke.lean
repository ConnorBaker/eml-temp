import EmlOptimizer.EgglogFFI

/-!
# EML Optimizer — Benchmark

Runs the EML superoptimizer with sound guarded rewrites and compares
extraction results against the paper's Table 4.

The egglog rules are loaded from eml_mvp.egg via `include`. The benchmark
declares variables as positive reals with non-zero logarithms.

Results are annotated with which guards are required for each target.
-/

/-- Read the egglog rules file. -/
def readRulesFile : IO String := do
  IO.FS.readFile "eml_mvp.egg"

/-- Benchmark setup: positive real variables. -/
def benchSetup : String :=
"(let $x0 (Var 0))
(let $x1 (Var 1))

; Declare inputs as positive reals.
(positive $x0)
(positive $x1)
; For mul/div lowering: assume ln(input) ≠ 0 (i.e., input ≠ 1).
(non-zero (Log $x0))
(non-zero (Log $x1))
"

/-- Benchmark targets and extraction. -/
def benchExtract : String :=
"(let $target_exp (Exp $x0))
(let $target_ln (Log $x0))
(let $target_neg (Neg $x0))
(let $target_inv (Inv $x0))
(let $target_sub (Sub $x0 $x1))
(let $target_add (Add $x0 $x1))
(let $target_mul (Mul $x0 $x1))
(let $target_div (Div $x0 $x1))

(run 10)

(extract $target_exp)
(extract $target_ln)
(extract $target_neg)
(extract $target_inv)
(extract $target_sub)
(extract $target_add)
(extract $target_mul)
(extract $target_div)
"

/-- Count EML tokens (RPN length = paper K metric). -/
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

/-- Check if result is pure EML (no semantic nodes). -/
def isPureEml (s : String) : Bool :=
  let semanticNodes : List String := ["Exp", "Log", "Neg", "Inv", "Add", "Sub", "Mul", "Div"]
  !semanticNodes.any fun (node : String) => (s.splitOn node).length > 1

def targetNames : Array String :=
  #["exp(x)", "ln(x)", "-x", "1/x", "x - y", "x + y", "x * y", "x / y"]

def paperCompilerK : Array Nat :=
  #[3, 7, 57, 65, 83, 27, 41, 105]

def paperDirectK : Array Nat :=
  #[3, 7, 15, 15, 11, 19, 17, 17]

def main : IO Unit := do
  IO.println "=== EML Superoptimizer Benchmark (Sound Guards) ==="
  IO.println ""
  IO.println "Guards: positive(x), principal-strip, non-zero, log-branch-ok"
  IO.println "Inputs: positive real, ln(x) ≠ 0"
  IO.println ""

  let ctx ← EgglogContext.new
  let rules ← readRulesFile
  let _ ← ctx.runProgram rules
  let _ ← ctx.runProgram benchSetup
  let output ← ctx.runProgram benchExtract

  let results := (output.splitOn "\n").toArray |>.filter (· != "")

  IO.println "| Target  | K    | Pure | Compiler K | Search K | vs Compiler |"
  IO.println "|---------|------|------|------------|----------|-------------|"

  for i in [:results.size.min targetNames.size] do
    if h₁ : i < results.size then
      if h₂ : i < targetNames.size then
        if h₃ : i < paperCompilerK.size then
          if h₄ : i < paperDirectK.size then
            let result := results[i]
            let name := targetNames[i]
            let compK := paperCompilerK[i]
            let dirK := paperDirectK[i]
            let k := countK result
            let pure := if isPureEml result then "yes" else "NO"
            let vsCompiler := if !isPureEml result then "stuck"
                              else if k < compK then "better"
                              else if k == compK then "match"
                              else s!"K={k}"
            IO.println s!"| {name}\t| {k}\t | {pure}  | {compK}\t\t    | {dirK}\t     | {vsCompiler}\t      |"

  IO.println ""
  IO.println "--- Raw results ---"
  for i in [:results.size.min targetNames.size] do
    if h₁ : i < results.size then
      if h₂ : i < targetNames.size then
        IO.println s!"{targetNames[i]}: K={countK results[i]} pure={isPureEml results[i]} {results[i]}"

  ctx.free
