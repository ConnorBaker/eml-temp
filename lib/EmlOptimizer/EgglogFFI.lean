/-!
# EML Optimizer — Egglog FFI

Lean declarations for the egglog C FFI bridge.
-/

/-- Opaque handle to an egglog context. -/
opaque EgglogContext.Pointed : NonemptyType
def EgglogContext : Type := EgglogContext.Pointed.type
instance : Nonempty EgglogContext := EgglogContext.Pointed.property

/-- Create a new egglog context with a fresh e-graph. -/
@[extern "eml_egglog_context_new"]
opaque EgglogContext.new : IO EgglogContext

/-- Free an egglog context. -/
@[extern "eml_egglog_context_free"]
opaque EgglogContext.free (ctx : @& EgglogContext) : IO Unit

/-- Run an egglog program string against the context.
    Returns the combined output of all commands. -/
@[extern "eml_egglog_run_program"]
opaque EgglogContext.runProgram (ctx : @& EgglogContext) (program : @& String) : IO String

/-- Extract the best term for a given expression.
    Returns the extracted s-expression string. -/
@[extern "eml_egglog_extract"]
opaque EgglogContext.extract (ctx : @& EgglogContext) (expr : @& String) (variants : UInt32) : IO String
