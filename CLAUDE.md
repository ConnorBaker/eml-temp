# EML/Egglog Superoptimizer

## Project

Equality saturation superoptimizer for the EML operator `eml(x, y) = exp(x) - ln(y)`.
Pure Rust implementation using egglog for rewriting. Nix flake provides the dev
environment (cargo, rustc, gcc).

## Build and test

```
cargo build --release                                              # Build all crates
cargo test                                                         # Run all tests
cargo run --release -p eml-search -- <max_k> <target>              # K-minimal tree search
cargo run --release -p eml-tools -- reduce <rules.egg>             # Reduce an EML tree
cargo run --release -p eml-tools -- smoke <layer.egg> -t <targets.csv>  # Smoke test
```

**Always test through the smoke harness** (`cargo run --release -p eml-tools -- smoke`),
never through ad-hoc bash scripts. The harness:
- Runs each layer file and extracts results
- Computes K in the paper's {1, eml} basis
- Checks purity (no semantic nodes in extracted tree)
- Compares against the paper's Table 4 values

To add a new test: add a new subcommand or test case in `crates/tools/`. Do NOT
use bash scripts to parse egglog output.

## Egglog reference

### Key features and their correct usage

**Rulesets and scheduling.** Separate rules into named rulesets. Use phased
scheduling to prevent exponential e-graph growth:
```lisp
(ruleset analysis)
(ruleset lower)
(ruleset simplify)
(run-schedule (repeat N
  (seq (saturate analysis)
       (repeat 1 lower)
       (saturate simplify)
       (saturate analysis))))
```
Do NOT combine lowering and simplification in the same `saturate` — the EML↔Sub
expansion creates a feedback loop.

**`constructor` adds to existing datatypes.** A `constructor` command can add a
new constructor to an existing sort AFTER the `datatype` declaration. This means
`core.egg` does not need to declare all constructors upfront. Each layer file can
add its own:
```lisp
(constructor Cos (Expr) Expr :cost 10000 :unextractable)
```

**`:unextractable` constructors.** Constructors marked `:unextractable` participate
in rewriting (rules can match them, rewrites produce them) but are NEVER included
in extraction output. The extractor picks the next-cheapest term from the e-class.
Use this for semantic constructors that should be lowered away — if lowering
succeeds, the EML form is extracted; if not, extraction fails rather than
producing a semantic node.

**`:subsume` on rewrites.** After a rewrite fires, the LHS is hidden from future
rule matching (but still exists for equality checking):
```lisp
(rewrite (Cos x) (Half (Add ...)) :subsume :ruleset lower)
```
Use this to prevent cycles where a semantic constructor (Cos) gets re-encountered
during lowering.

**`push`/`pop` for scoped reasoning.** Saves and restores the entire e-graph.
Use for conditional reasoning where assumptions are valid in a scope:
```lisp
(push)
(principal-strip (Mul $I (Var 0)))  ; assume |x| ≤ π
(run-schedule ...)
(extract $target)
(pop)
; Main e-graph is unaffected
```
WARNING: within the pushed scope, false merges still corrupt that scope's e-graph.
Only assert facts that are actually true in the intended domain.

**`(!= a b)` is e-class inequality.** Succeeds when `a` and `b` are NOT in the
same e-class. Sound for ground expressions: if the rules can't derive `a = b`,
then `a ≠ b` (assuming the rules are sound and complete for the domain). For
variable expressions, it's conditional: `(!= Log(Var 0) $Zero)` holds because
`Var 0 ≠ One`, meaning the result is valid for `x ≠ 1`.

**BigRat sort.** Exact rational arithmetic. Literals:
`(bigrat (bigint N) (bigint D))`. Supports `+`, `-`, `*`, `/`, `neg`, `abs`,
`<`, `>`, `<=`, `>=`. Use for `im-pi-coeff` tracking.

**Container sorts.** `Vec<T>`, `Set<T>`, `Map<K,V>`, `MultiSet<T>` available.
Declare with `(sort MySet (Set Expr))`.

**`UnstableFn` sort.** First-class function values with partial application:
```lisp
(sort IntToStr (UnstableFn (i64) String))
(let $f (unstable-fn "MyConstructor" partial-arg))
(unstable-app $f remaining-arg)
```

**Function merge strategies.** `:merge old` keeps first value. `:merge new` keeps
latest. `:merge (min old new)` for lattice. `:no-merge` panics on conflict
(good for development). For `im-pi-coeff`, use `:merge old` since the first
computed value should be correct.

### Common pitfalls

**EML↔Sub expansion loop.** The birewrite `EML(a,b) ↔ Sub(Exp(a), Log(b))`
causes exponential growth. Fix: put collapse (Sub→EML) in `lower` and expansion
(EML→Sub) in `simplify`, run them in separate phases.

**Unguarded `Log(Exp(x)) → x` causes false merges.** This is unsound on ℂ.
`ln(exp(5i)) = 5i - 2πi ≠ 5i`. The e-graph will derive false equalities
(e.g., `cos(x) = 1`). ALWAYS guard with `principal-strip` or use push/pop
with scoped assertions.

**`im-pi-coeff` does not propagate through `Log` of complex values.** For
`Log(z)` where `z` is not positive real, `Im(Log(z))/π = arg(z)/π` depends
on both Re(z) and Im(z). The analysis can only handle: Log(positive) → 0,
Log(negative real) → 1 (seeded manually), Log(purely imaginary) → ±1/2
(requires detecting zero real part).

**`Div(a, b)` im-pi-coeff propagation.** `Im(a/b)/π ≠ Im(a)/π` when `b` is
real. The correct formula is `Im(a/b)/π = Im(a)/(b·π)`. Since we don't track
b's real value, only propagate for both-real case. The `Half` rule handles
the specific case of division by 2.

### Paper repository

github.com/VA00/SymbolicRegressionPackage:
- `EML_toolkit/EmL_compiler/eml_compiler_v4.py` — the compiler
- `EML_toolkit/EmL_compiler/eml_compiler_clean_math_v0.py` — patches neg to avoid Log(0)
- `EML_toolkit/EmL_verification/rust_verify.log` — verification witnesses
- `rust_autogen_search/` — Sheffer completeness checker (NOT K-minimal search)
- `EML_toolkit/EmL_recognizer/` — GPU CUDA search for K-minimal forms

## Architecture

### Workspace layout

- `crates/dag/` — expr-dag library (ExprDag, normalization)
- `crates/search/` — eml-search binary (K-minimal tree search)
- `crates/tools/` — eml-tools binary with subcommands: reduce, smoke
- `bases/eml/` — EML-specific data (layers/*.egg, search_results/, bench_c/, reduce.egg, targets.csv)
- `survey/` — CPU/GPU measurement scripts and data
- `flake.nix` — Nix dev environment (provides cargo, rustc, gcc)

### Layers (in `bases/eml/layers/`)

Each layer is a separate .egg file that includes previous layers.
- `core.egg` — datatype, rulesets, zero class, extended-real rules, im-pi-coeff analysis
- `layer1_exp_ln.egg` — exp/ln witnesses, verified
- `layer2_arithmetic.egg` — all arithmetic, verified (sub/neg/inv/add/mul/div/sqr/half/sqrt)
- `layer3_complex.egg` — i and π (i²=-1 proved, π lowering in progress)
- Layers 4-6 planned: hyperbolic, trig, inverse functions

### Semantic layers

**Strict (evalStrict?):** partial semantics on ℂ, ln(0) undefined.
**Extended-real (evalRuntime?):** ln(0) = -∞, exp(-∞) = 0. NegInf/PosInf as
symbolic constructors. Most EML lowering uses this layer.

### Key K results (extended-real, positive real inputs)

| Target | K | Paper Compiler K | Paper Search K |
|--------|---|------------------|----------------|
| exp(x) | 3 | 3 | 3 |
| ln(x) | 7 | 7 | 7 |
| -x | 5 | 57 | 15 |
| 1/x | 5 | 65 | 15 |
| x-y | 11 | 83 | 11 |
| x+y | 15 | 27 | 19 |
| x*y | 21 | 41 | 17 |
| x/y | 17 | 105 | 17 |

NegInf as terminal gives K=5 for neg/inv. Expanded to pure {1,eml}: K=15.
