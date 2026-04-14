# EML/Egglog Superoptimizer: Findings

## What this project does

Implements an egglog-based superoptimizer for the EML operator
`eml(x, y) = exp(x) - ln(y)` from [arXiv:2603.21852](https://arxiv.org/abs/2603.21852).
The paper proves that `{1, eml}` is a computationally complete basis for a
36-primitive scientific calculator. This project attempts to use equality
saturation to find short EML encodings of standard functions.

## Architecture

- **Lean 4** (`lib/`): partial semantics over C with explicit `EvalError`,
  witness structure with side conditions, FFI to egglog via Rust
- **Egglog** (`eml_mvp.egg`, `eml_v2.egg`, `bench_bottomup.egg`):
  superoptimizer rules with analysis hierarchy and cost model
- **Rust FFI** (`ffi/`): bridges egglog's Rust API to Lean's C ABI
- **Nix flake**: reproducible dev environment with Lean 4, Mathlib, Cargo

## Key results

### What works

| Target | K | Pure EML | Paper Compiler K | Paper Search K |
|--------|---|----------|------------------|----------------|
| exp(x) | 3 | yes | 3 | 3 |
| ln(x)  | 7 | yes | 7 | 7 |
| x - y  | 11 | yes | 83 | 11 |

These three targets match the paper's direct search K values using sound
algebraic guards.

### What doesn't work yet

| Target | Status | Paper Search K | Blocking issue |
|--------|--------|----------------|----------------|
| -x     | stuck  | 15 | Sub(0, x) blocked: 0 is zero |
| 1/x    | stuck  | 15 | requires neg, which is stuck |
| x + y  | stuck  | 19 | requires neg for Sub(a, Neg(b)) |
| x * y  | stuck  | 17 | requires non-zero(ln(x)), unprovable for x=1 |
| x / y  | stuck  | 17 | requires mul, which is stuck |

## The core technical problem

The EML lowering path is:
```
Sub(a, b) → EML(Log(a), Exp(b))
```
This requires `a ≠ 0` (so `Exp(Log(a)) = a`) and `b` in the principal
strip (so `Log(Exp(b)) = b`).

For `neg(x) = 0 - x`, the first argument is 0, which IS zero. The guard
correctly blocks this. The paper's compiler avoids this with a "clean math"
identity: `neg(z) = 1 - (e - ((e-1) - z))`, where all Sub first-arguments
are non-zero constants (1, e, e-1). This produces K=29, not K=15.

For `mul(x, y) = exp(ln(x) + ln(y))`, the inner `Add(Log(x), Log(y))`
lowers through `Sub(Log(x), Neg(Log(y)))`, which needs `non-zero(Log(x))`.
For general positive x, `ln(x) = 0` when `x = 1`. This is a genuine
mathematical constraint, not an encoding limitation.

## Soundness approach

### The zero class

The e-graph proves `ln(1) = 0` purely through symbolic rewriting:
1. `Log(One) → EML(One, EML(EML(One, One), One))` (ln witness)
2. EML expansion: `→ Sub(Exp(One), Log(EML(EML(One, One), One)))`
3. `EML(EML(One, One), One) = Exp(Exp(One))` (through exp witness chain)
4. `Log(Exp(Exp(One))) → Exp(One)` (principal-strip guard passes)
5. `Sub(Exp(One), Exp(One))` matches `Sub(a, a) → Zero`

No floating-point arithmetic is involved. The e-graph's structural equality
IS the exact arithmetic.

### The `!=` guard

`(!= e $Zero)` checks e-class inequality: "e is not currently in the same
e-class as the zero element." This is sound for ground expressions because
our rules are individually sound — if the e-graph can't derive `exp(1) = 1`,
it's because `exp(1) ≠ 1`. For variable expressions, the check is
conditionally sound: `(!= Log(Var 0) $Zero)` succeeds because `Var 0`
is not in the same e-class as `One`, which means the result is valid
for all x ≠ 1.

### Analysis hierarchy

```
positive(e)     ⟹  real-valued(e)
real-valued(e)  ⟹  principal-strip(e)
Log(z) is always principal-strip (by definition of principal branch)
log-branch-ok(e) requires positive(e) (for the ln witness)
```

## Why the e-graph blows up

Two interacting problems:

1. **The EML↔semantic expansion loop.** The birewrite
   `EML(a, b) ↔ Sub(Exp(a), Log(b))` creates semantic nodes from every EML
   node, which trigger creation of new EML nodes, ad infinitum.

2. **Recursive lowering depth.** Lowering `neg(x)` to pure EML requires
   ~7 levels of Sub→EML lowering, each creating Exp/Log wrappers that need
   their own lowering. Each level multiplies the node count.

### Attempted solutions

**Phased scheduling** (`eml_v2.egg`): separate rules into analysis, lower,
simplify, enumerate rulesets. Run analysis to fixpoint, enumerate EML trees,
then interleave lowering+simplification. Reduces blowup from the expansion
loop but doesn't prevent blowup from recursive lowering.

**Bottom-up enumeration** (`bench_bottomup.egg`): generate K≤13 EML trees,
expand each to semantic form, let algebraic simplification merge equivalent
forms. Generates ~120K EML nodes without blowup. But the expanded forms
don't simplify to targets because the algebraic simplification rules are
insufficient. Adding stronger simplification rules (commutativity,
associativity, Sub/Add distribution) causes the e-graph to explode again.

The fundamental tension: simplification rules powerful enough to match targets
are also powerful enough to cause exponential e-graph growth.

## What the paper's repository contains

- `eml_compiler_v4.py`: the compiler. `neg(z) = sub(zero, z)` where
  `zero = log(1)`, then `sub(a, b) = eml(log(a), exp(b))`. This goes
  through `log(log(1)) = log(0)` which is undefined. Compiler K for neg = 57.
- `eml_compiler_clean_math_v0.py`: patches neg to avoid `log(0)`:
  `neg(z) = sub(1, sub(e, sub(sub(e, 1), z)))`. All intermediates defined.
- `rust_autogen_search/`: NOT the K-minimal search. It's a Sheffer
  completeness checker that tests whether small primitive sets form
  complete bases.
- The K=15/17 direct search results come from GPU CUDA code in
  `EML_toolkit/EmL_recognizer/` which enumerates EML trees and evaluates
  them on complex test points using IEEE floating-point.

The paper's direct search operates in extended-real/IEEE semantics where
`ln(0) = -∞` and `exp(-∞) = 0`. The K=15 form for neg likely goes through
`ln(0)` at x=1 but produces the correct answer through IEEE cancellation.

## Open questions

1. **Can directed simplification help?** Only simplify expressions that
   could match a specific target, using the target as a "demand" signal.

2. **Can egglog's proof system identify preconditions?** With `--proofs`,
   each extracted EML tree comes with a derivation that records which
   guards were used, giving exact side conditions for Lean certification.

3. **Is there a purely symbolic path for neg at K < 29?** The clean-math
   compiler produces K=29. The paper's K=15 uses IEEE semantics. Is there
   a form between 15 and 29 that's algebraically sound without IEEE tricks?

4. **Can we encode extended-real semantics soundly in egglog?** Add
   `NegInf` to the Expr datatype with rules `Log($Zero) → NegInf`,
   `Exp(NegInf) → $Zero`, `Sub(a, NegInf) → a`. This would be a second
   semantic layer (the plan's `evalRuntime?`) operating alongside the
   strict layer.

## Files

| File | Purpose |
|------|---------|
| `eml_mvp.egg` | Sound guarded rules with `(!= e $Zero)` guards |
| `eml_v2.egg` | Phased scheduling with separate rulesets |
| `bench_bottomup.egg` | Bottom-up EML enumeration approach |
| `bench_real_positive.egg` | Benchmark driver for eml_v2.egg |
| `witnesses.json` | Machine-readable witness database |
| `eml_egglog_plan.md` | Original implementation plan |
| `lib/EmlOptimizer/` | Lean formalization |
| `ffi/` | Rust/C FFI bridge to egglog |
| `test/EmlSmoke.lean` | Lean benchmark executable |
