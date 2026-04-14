import EmlOptimizer.EgglogFFI

/-!
# EML Config Test

Tests how different egglog configurations affect the superoptimizer:
- Default (seminaive, no term-encoding)
- Term encoding (explicit UF tables)
- Naive mode (evaluate all tuples, not just new)
- Threading (parallel rule evaluation)

For each config, runs layer 2 arithmetic and reports K values
for the key targets where we have gaps with the paper.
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

structure Config where
  name : String
  termEncoding : Bool := false
  proofs : Bool := false
  seminaive : Bool := true
  threads : UInt32 := 1

def runConfig (cfg : Config) : IO Unit := do
  IO.print s!"  {cfg.name}..."
  let te : UInt32 := if cfg.termEncoding then 1 else 0
  let pr : UInt32 := if cfg.proofs then 1 else 0
  let sn : UInt32 := if cfg.seminaive then 1 else 0
  if cfg.threads != 1 then
    EgglogContext.setThreads cfg.threads
  let ctx ← EgglogContext.newConfigured te pr sn
  let rules ← IO.FS.readFile "layers/layer2_arithmetic.egg"
  let _ ← ctx.runProgram rules
  let targets := #["$target_exp", "$target_ln", "$target_sub", "$target_neg",
                    "$target_inv", "$target_add", "$target_mul", "$target_div"]
  let names := #["exp(x)", "ln(x)", "x-y", "-x", "1/x", "x+y", "x*y", "x/y"]
  let searchK := #[3, 7, 11, 15, 15, 19, 17, 17]
  let mut extractCmd := ""
  for t in targets do
    extractCmd := extractCmd ++ s!"(extract {t})\n"
  let output ← ctx.runProgram extractCmd
  let tuples ← ctx.numTuples
  ctx.free
  let lines := (output.splitOn "\n").toArray |>.filter (· != "")
  IO.println s!" {tuples} tuples"
  let mut matchCount := (0 : Nat)
  for i in [:lines.size.min names.size] do
    if h₁ : i < lines.size then
      if h₂ : i < names.size then
        if h₃ : i < searchK.size then
          let k := countK lines[i]
          let pure := isPureEml lines[i]
          let sk := searchK[i]
          let status := if !pure then "STUCK"
                        else if k == sk then "="
                        else if k < sk then "<"
                        else s!">{k - sk}"
          if pure && k <= sk then matchCount := matchCount + 1
          IO.println s!"    {names[i]}\tK={k}\t{status}\tsearch={sk}"
  IO.println s!"    Match/beat search: {matchCount}/8"

def main : IO Unit := do
  IO.println "EML Config Comparison Test"
  IO.println "========================="
  IO.println ""

  -- NOTE: rayon global thread pool can only be set once (std::sync::Once).
  -- Run single-threaded configs first, then multi-threaded.
  -- After the first threads=0 config, all subsequent configs use the global pool.
  let configs : Array Config := #[
    { name := "default (seminaive, 1 thread)" },
    { name := "naive + 1 thread",            seminaive := false },
    { name := "term-encoding + seminaive",   termEncoding := true },
    { name := "term-encoding + naive",       termEncoding := true, seminaive := false },
    { name := "proofs + seminaive",          proofs := true },
    -- Multi-threaded configs (sets global pool, affects all after)
    { name := "default + all threads",       threads := 0 },
    { name := "term-encoding + all threads", termEncoding := true, threads := 0 }
  ]

  for cfg in configs do
    IO.println ""
    try
      runConfig cfg
    catch e =>
      IO.println s!"  ERROR: {e}"
