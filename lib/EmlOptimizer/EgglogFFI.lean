/-!
# EML Optimizer — Egglog FFI

Lean declarations for the egglog C FFI bridge.
-/

/-- Opaque handle to an egglog context. -/
opaque EgglogContext.Pointed : NonemptyType
def EgglogContext : Type := EgglogContext.Pointed.type
instance : Nonempty EgglogContext := EgglogContext.Pointed.property

/-- Set the global thread pool size. Call before creating any context.
    0 = use all available cores. -/
@[extern "eml_egglog_set_threads"]
opaque EgglogContext.setThreads (numThreads : UInt32) : IO Unit

/-- Create a new egglog context with default settings (seminaive, no proofs). -/
@[extern "eml_egglog_context_new"]
opaque EgglogContext.new : IO EgglogContext

/-- Create a new egglog context with configuration.
    - termEncoding: use explicit UF tables (enables proof tracking)
    - proofs: enable proof generation (implies termEncoding)
    - seminaive: use seminaive evaluation (default true; false = naive) -/
@[extern "eml_egglog_context_new_configured"]
opaque EgglogContext.newConfigured
    (termEncoding : UInt32) (proofs : UInt32) (seminaive : UInt32) : IO EgglogContext

/-- Free an egglog context. -/
@[extern "eml_egglog_context_free"]
opaque EgglogContext.free (ctx : @& EgglogContext) : IO Unit

/-- Run an egglog program string against the context. -/
@[extern "eml_egglog_run_program"]
opaque EgglogContext.runProgram (ctx : @& EgglogContext) (program : @& String) : IO String

/-- Extract the best term for a given expression. -/
@[extern "eml_egglog_extract"]
opaque EgglogContext.extract
    (ctx : @& EgglogContext) (expr : @& String) (variants : UInt32) : IO String

/-- Get the number of tuples (rows) in the e-graph. -/
@[extern "eml_egglog_num_tuples"]
opaque EgglogContext.numTuples (ctx : @& EgglogContext) : IO Nat
