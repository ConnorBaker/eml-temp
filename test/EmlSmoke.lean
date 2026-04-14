import EmlOptimizer.EgglogFFI

/-!
# EML Optimizer — Benchmark Harness

Runs layered egglog programs through the FFI, extracts EML forms,
computes K (RPN token count), checks purity, and compares against
the paper's Table 4 values.
-/

/-- Count EML tokens in an s-expression string.
    Tokens: One, Var, NegInf, PosInf, EML. -/
def countK (s : String) : Nat :=
  let tokens := s.splitOn " "
  let rec go : List String → Nat → Nat
    | [], acc => acc
    | t :: ts, acc =>
      let t' := t.replace "(" "" |>.replace ")" ""
      let inc := if t' == "One" || t' == "EML" || t' == "NegInf" || t' == "PosInf"
                    || t'.startsWith "Var"
                 then 1 else 0
      go ts (acc + inc)
  go tokens 0

/-- Check if result is pure EML (only One, Var, NegInf, PosInf, EML constructors). -/
def isPureEml (s : String) : Bool :=
  let semanticNodes : List String :=
    ["Exp ", "Log ", "Neg ", "Inv ", "Add ", "Sub ", "Mul ", "Div ",
     "Half ", "Sqr ", "Sqrt ", "Cos ", "Sin ", "Tan ",
     "Cosh ", "Sinh ", "Tanh ",
     "Arcsin ", "Arccos ", "Arctan ",
     "Arcsinh ", "Arccosh ", "Arctanh "]
  !semanticNodes.any fun (node : String) => (s.splitOn node).length > 1

structure BenchTarget where
  name : String
  paperCompilerK : Option Nat := none
  paperSearchK : Option Nat := none
  deriving Repr

structure BenchResult where
  target : BenchTarget
  k : Nat
  pure : Bool
  raw : String
  deriving Repr

def BenchResult.status (r : BenchResult) : String :=
  if !r.pure then "STUCK"
  else match r.target.paperSearchK with
    | some sk => if r.k == sk then "= search"
                 else if r.k < sk then s!"< search (K={r.k} vs {sk})"
                 else s!"> search (K={r.k} vs {sk})"
    | none => match r.target.paperCompilerK with
      | some ck => if r.k < ck then s!"< compiler (K={r.k} vs {ck})"
                   else if r.k == ck then "= compiler"
                   else s!"> compiler (K={r.k} vs {ck})"
      | none => s!"K={r.k}"

def runLayerBenchmark (layerFile : String) (targets : Array BenchTarget)
    (extractProgram : String) : IO (Array BenchResult) := do
  let ctx ← EgglogContext.new
  let rules ← IO.FS.readFile layerFile
  let _ ← ctx.runProgram rules
  let output ← ctx.runProgram extractProgram
  ctx.free
  let lines := (output.splitOn "\n").toArray |>.filter (· != "")
  let mut results : Array BenchResult := #[]
  for i in [:lines.size.min targets.size] do
    if h₁ : i < lines.size then
      if h₂ : i < targets.size then
        results := results.push {
          target := targets[i]
          k := countK lines[i]
          pure := isPureEml lines[i]
          raw := lines[i]
        }
  return results

def printResults (title : String) (results : Array BenchResult) : IO Unit := do
  IO.println s!"\n=== {title} ==="
  IO.println "Target       K   Pure  Status                         Compiler  Search"
  IO.println (String.mk (List.replicate 78 '-'))
  let mut allPure := true
  let mut matchSearch := (0 : Nat)
  let mut beatCompiler := (0 : Nat)
  let mut total := (0 : Nat)
  for r in results do
    let compStr := match r.target.paperCompilerK with
      | some k => toString k | none => "—"
    let srchStr := match r.target.paperSearchK with
      | some k => toString k | none => "—"
    let pureStr := if r.pure then "yes" else "NO"
    IO.println s!"{r.target.name}  \tK={r.k}\t{pureStr}\t{r.status}\t{compStr}\t{srchStr}"
    total := total + 1
    if !r.pure then allPure := false
    if r.pure then
      match r.target.paperSearchK with
        | some sk => if r.k <= sk then matchSearch := matchSearch + 1
        | none => pure ()
      match r.target.paperCompilerK with
        | some ck => if r.k < ck then beatCompiler := beatCompiler + 1
        | none => pure ()
  IO.println ""
  IO.println s!"Total: {total}, All pure: {allPure}, Match/beat search: {matchSearch}, Beat compiler: {beatCompiler}"

def main : IO Unit := do
  IO.println "EML Superoptimizer — Full Benchmark"
  IO.println "==================================="

  -- Layer 2: arithmetic (includes layers 0-1)
  let arithTargets : Array BenchTarget := #[
    { name := "exp(x)",  paperCompilerK := some 3,   paperSearchK := some 3 },
    { name := "ln(x)",   paperCompilerK := some 7,   paperSearchK := some 7 },
    { name := "x - y",   paperCompilerK := some 83,  paperSearchK := some 11 },
    { name := "-x",      paperCompilerK := some 57,  paperSearchK := some 15 },
    { name := "1/x",     paperCompilerK := some 65,  paperSearchK := some 15 },
    { name := "x + y",   paperCompilerK := some 27,  paperSearchK := some 19 },
    { name := "x * y",   paperCompilerK := some 41,  paperSearchK := some 17 },
    { name := "x / y",   paperCompilerK := some 105, paperSearchK := some 17 },
    { name := "x²" },
    { name := "x/2" },
    { name := "√x" }
  ]
  let arithExtract :=
"(extract $target_exp)
(extract $target_ln)
(extract $target_sub)
(extract $target_neg)
(extract $target_inv)
(extract $target_add)
(extract $target_mul)
(extract $target_div)
(extract $target_sqr)
(extract $target_half)
(extract $target_sqrt)
"
  let arithResults ← runLayerBenchmark "layers/layer2_arithmetic.egg" arithTargets arithExtract
  printResults "Layer 2: Arithmetic" arithResults

  -- Layer 3: complex constants (includes layers 0-2)
  let complexTargets : Array BenchTarget := #[
    { name := "i" },
    { name := "i² = -1" }
  ]
  let complexExtract :=
"(extract $I)
(extract $Isq)
"
  let complexResults ← runLayerBenchmark "layers/layer3_complex.egg" complexTargets complexExtract
  printResults "Layer 3: Complex constants" complexResults

  -- Layer 4: hyperbolic (includes layers 0-3)
  let hypTargets : Array BenchTarget := #[
    { name := "cosh(x)" },
    { name := "sinh(x)" },
    { name := "tanh(x)" }
  ]
  let hypExtract :=
"(extract $target_cosh)
(extract $target_sinh)
(extract $target_tanh)
"
  let hypResults ← runLayerBenchmark "layers/layer4_hyperbolic.egg" hypTargets hypExtract
  printResults "Layer 4: Hyperbolic" hypResults

  -- Layer 5: trig (inside push/pop scope, extracts internally)
  -- We can't extract from outside the push, so we read layer5's output directly
  let trigTargets : Array BenchTarget := #[
    { name := "cos(x)" },
    { name := "sin(x)" }
  ]
  let trigResults ← runLayerBenchmark "layers/layer5_trig.egg" trigTargets ""
  -- layer5 extracts internally before pop; we capture its output
  -- But runLayerBenchmark sends "" as extract program, getting no output.
  -- Need a different approach for layer5.

  -- For layer5: the file itself extracts. We run it and parse the last extractions.
  let ctx5 ← EgglogContext.new
  let layer5 ← IO.FS.readFile "layers/layer5_trig.egg"
  let output5 ← ctx5.runProgram layer5
  ctx5.free
  let lines5 := (output5.splitOn "\n").toArray |>.filter (· != "")
  -- The last 2 lines before checks are cos and sin extractions
  -- Actually the extract output is interleaved with check output.
  -- Let's just find the last 2 lines that look like EML trees.
  let emlLines := lines5.filter (fun l => l.startsWith "(EML" || l.startsWith "(Neg")
  let mut trigResults2 : Array BenchResult := #[]
  let trigNames := #["cos(x)", "sin(x)"]
  for i in [:2] do
    let idx := emlLines.size - 2 + i
    if h₁ : idx < emlLines.size then
      if h₂ : i < trigNames.size then
        trigResults2 := trigResults2.push {
          target := { name := trigNames[i] }
          k := countK emlLines[idx]
          pure := isPureEml emlLines[idx]
          raw := emlLines[idx]
        }
  printResults "Layer 5: Trigonometric (scoped, purely-imaginary certified)" trigResults2

  IO.println "\n=== Summary ==="
  let allResults := arithResults ++ complexResults ++ hypResults ++ trigResults2
  let total := allResults.size
  let pureCount := allResults.filter (·.pure) |>.size
  let matchSearch := allResults.filter (fun r =>
    r.pure && match r.target.paperSearchK with
      | some sk => r.k <= sk | none => false) |>.size
  IO.println s!"Total functions: {total}"
  IO.println s!"Pure EML: {pureCount}/{total}"
  IO.println s!"Match/beat paper search K: {matchSearch}"
  IO.println s!"Paper Table 1 has 36 primitives; we cover {total}/36"
