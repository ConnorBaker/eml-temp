import EmlOptimizer.EgglogFFI

/-!
# EML Optimizer — Benchmark Harness

Runs layered egglog programs through the FFI, extracts EML forms,
computes K (RPN token count), checks purity, and compares against
the paper's Table 4 values.

Usage: `lake exe emlSmoke` from the project root.
-/

/-- Count tokens in the paper's {1, eml} basis. -/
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

/-- Check if result is pure {1, Var, EML} (no semantic or extended-real nodes). -/
def isPureEml (s : String) : Bool :=
  let nonPure : List String :=
    ["Exp ", "Log ", "Neg ", "Inv ", "Add ", "Sub ", "Mul ", "Div ",
     "Half ", "Sqr ", "Sqrt ", "Cos ", "Sin ", "Tan ",
     "Cosh ", "Sinh ", "Tanh ",
     "Arcsin ", "Arccos ", "Arctan ",
     "Arcsinh ", "Arccosh ", "Arctanh ",
     "NegInf", "PosInf"]
  !nonPure.any fun (node : String) => (s.splitOn node).length > 1

structure BenchTarget where
  name : String
  paperCompilerK : Option Nat := none
  paperSearchK : Option Nat := none

structure BenchResult where
  target : BenchTarget
  k : Nat
  pure : Bool
  raw : String

def BenchResult.status (r : BenchResult) : String :=
  if !r.pure then "STUCK"
  else match r.target.paperSearchK with
    | some sk => if r.k == sk then "= search"
                 else if r.k < sk then s!"< search ({r.k} vs {sk})"
                 else s!"> search ({r.k} vs {sk})"
    | none => s!"K={r.k}"

/-- Configuration for egglog context creation. -/
structure EgglogConfig where
  termEncoding : Bool := false
  proofs : Bool := false
  seminaive : Bool := true
  threads : UInt32 := 1

/-- Create an egglog context with the given configuration. -/
def mkContext (cfg : EgglogConfig) : IO EgglogContext := do
  if cfg.threads != 1 then
    EgglogContext.setThreads cfg.threads
  let te : UInt32 := if cfg.termEncoding then 1 else 0
  let pr : UInt32 := if cfg.proofs then 1 else 0
  let sn : UInt32 := if cfg.seminaive then 1 else 0
  EgglogContext.newConfigured te pr sn

/-- Run a layer .egg file and extract results for the given targets. -/
def runLayer (cfg : EgglogConfig) (layerFile : String) (targets : Array BenchTarget)
    (extractProgram : String) : IO (Array BenchResult) := do
  let ctx ← mkContext cfg
  let rules ← IO.FS.readFile layerFile
  let _ ← ctx.runProgram rules
  let output ← ctx.runProgram extractProgram
  let tuples ← ctx.numTuples
  ctx.free
  IO.println s!"  [{layerFile}] {tuples} tuples"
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

/-- Print benchmark results as a table. -/
def printResults (title : String) (results : Array BenchResult) : IO Unit := do
  IO.println s!"\n=== {title} ==="
  IO.println "Target       K   Pure  Status                         Compiler  Search"
  IO.println (String.mk (List.replicate 78 '-'))
  let mut matchSearch := (0 : Nat)
  let mut beatCompiler := (0 : Nat)
  for r in results do
    let compStr := match r.target.paperCompilerK with
      | some k => toString k | none => "—"
    let srchStr := match r.target.paperSearchK with
      | some k => toString k | none => "—"
    let pureStr := if r.pure then "yes" else "NO"
    IO.println s!"{r.target.name}  \tK={r.k}\t{pureStr}\t{r.status}\t{compStr}\t{srchStr}"
    if r.pure then
      match r.target.paperSearchK with
        | some sk => if r.k <= sk then matchSearch := matchSearch + 1
        | none => pure ()
      match r.target.paperCompilerK with
        | some ck => if r.k < ck then beatCompiler := beatCompiler + 1
        | none => pure ()
  IO.println s!"  Match/beat search: {matchSearch}, Beat compiler: {beatCompiler}"

def main : IO Unit := do
  let cfg : EgglogConfig := { threads := 0 }  -- use all cores
  IO.println "EML Superoptimizer — Full Benchmark"
  IO.println s!"Config: threads={cfg.threads} seminaive={cfg.seminaive} termEncoding={cfg.termEncoding} proofs={cfg.proofs}"

  -- Layer 2: arithmetic
  let arithTargets : Array BenchTarget := #[
    { name := "exp(x)",  paperCompilerK := some 3,   paperSearchK := some 3 },
    { name := "ln(x)",   paperCompilerK := some 7,   paperSearchK := some 7 },
    { name := "x - y",   paperCompilerK := some 83,  paperSearchK := some 11 },
    { name := "-x",      paperCompilerK := some 57,  paperSearchK := some 15 },
    { name := "1/x",     paperCompilerK := some 65,  paperSearchK := some 15 },
    { name := "x + y",   paperCompilerK := some 27,  paperSearchK := some 19 },
    { name := "x * y",   paperCompilerK := some 41,  paperSearchK := some 17 },
    { name := "x / y",   paperCompilerK := some 105, paperSearchK := some 17 },
    { name := "x²" }, { name := "x/2" }, { name := "√x" }
  ]
  let arithResults ← runLayer cfg "layers/layer2_arithmetic.egg" arithTargets
    "(extract $target_exp)\n(extract $target_ln)\n(extract $target_sub)\n(extract $target_neg)\n(extract $target_inv)\n(extract $target_add)\n(extract $target_mul)\n(extract $target_div)\n(extract $target_sqr)\n(extract $target_half)\n(extract $target_sqrt)"
  printResults "Layer 2: Arithmetic" arithResults

  -- Layer 4: hyperbolic
  let hypTargets : Array BenchTarget := #[
    { name := "cosh(x)" }, { name := "sinh(x)" }, { name := "tanh(x)" }
  ]
  let hypResults ← runLayer cfg "layers/layer4_hyperbolic.egg" hypTargets
    "(extract $target_cosh)\n(extract $target_sinh)\n(extract $target_tanh)"
  printResults "Layer 4: Hyperbolic" hypResults

  -- Layer 5: trig (extracts internally before pop)
  let trigTargets : Array BenchTarget := #[
    { name := "cos(x)" }, { name := "sin(x)" }
  ]
  let ctx5 ← mkContext cfg
  let layer5 ← IO.FS.readFile "layers/layer5_trig.egg"
  let output5 ← ctx5.runProgram layer5
  let tuples5 ← ctx5.numTuples
  ctx5.free
  IO.println s!"  [layers/layer5_trig.egg] {tuples5} tuples"
  let emlLines := ((output5.splitOn "\n").toArray |>.filter (·.startsWith "(EML"))
  let mut trigResults : Array BenchResult := #[]
  for i in [:2] do
    let idx := emlLines.size - 2 + i
    if h₁ : idx < emlLines.size then
      if h₂ : i < trigTargets.size then
        trigResults := trigResults.push {
          target := trigTargets[i]
          k := countK emlLines[idx]
          pure := isPureEml emlLines[idx]
          raw := emlLines[idx]
        }
  printResults "Layer 5: Trigonometric" trigResults

  -- Summary
  let allResults := arithResults ++ hypResults ++ trigResults
  let total := allResults.size
  let pureCount := allResults.filter (·.pure) |>.size
  let matchCount := allResults.filter (fun r =>
    r.pure && match r.target.paperSearchK with
      | some sk => r.k <= sk | none => false) |>.size
  IO.println s!"\n=== Summary ==="
  IO.println s!"Functions: {total}, Pure EML: {pureCount}/{total}, Match/beat search: {matchCount}"
