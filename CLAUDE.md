# EML/Egglog Superoptimizer

## Project

Equality saturation superoptimizer for the EML operator `eml(x, y) = exp(x) - ln(y)`.
Pure Rust implementation using egglog for rewriting. Nix flake provides the dev
environment (cargo, rustc, gcc).

## Build and test

```
cargo build --release        # Build all crates
cargo test                   # Run all tests (~30 tests, ~15s)
cargo test -- --ignored      # Include egglog-based audit oracle tests (~30s)
```

### Rule-tracing builds are isolated

`rule_tracing_e2e::captures_rule_firings_for_mul_k3` rebuilds
`crates/search` with `--features rule-tracing` into its own
target directory (`target/rule-tracing-e2e/`) so the canonical
`target/release/tree-search` stays untouched. Any subsequent
benchmark or timing run sees the non-tracing binary at full
speed. If you invoke `cargo build --features rule-tracing`
manually into the default `target/`, expect the resulting
binary to run 3-4 orders of magnitude slower (each rule firing
stalls the kernel while the host drains stdout); force a rebuild
by touching one of the kernel sources
(`crates/gpu-search/src/kernel_search.cu`,
`kernel_tt.cu`, `kernel_pilot.cu`, `kernel_tt_pilot.cu`, or
`kernel_frontier_ep.cu`, `kernel_tt_frontier_ep.cu`) and rebuilding
without the feature.

## Tools

```
# Search for K-minimal trees
cargo run --release -p tree-search -- search <max_k> <target> --base eml

# Reduce a tree via the generated kernel-rule oracle
echo '<sexp>' | cargo run --release -p tree-search -- reduce --base eml

# Smoke test (egglog benchmark)
cargo run --release -p rewrite-tools -- smoke <layer.egg> -t <targets.csv>

# Generate bench_c files and reductions.csv for a base (the full pipeline).
# With no --rules, reductions use the generated kernel-rule oracle for the
# selected base (EML: bases/eml/kernel_rules.egg, TT: bases/tt/rules.egg).
cargo run --release -p tree-search -- generate \
    --base eml \
    --bench-dir bases/eml/bench_c \
    --reductions bases/eml/reductions.csv
```

The `generate` command caches results in `reductions.csv`. Existing entries
are preserved when their reduction vocabulary matches the active reduction
mode. Switching from the legacy Herbie-style rule files to generated kernel
rules invalidates stale cached reductions automatically. New cache files carry
`mode,basis,rule_hash` columns so rule-file changes are detected structurally;
old four-column cache files are still readable but their entries are
recomputed before reuse in kernel-rule mode. To force a full re-search, delete
`reductions.csv` first.

## GPU search pipeline

`tree-search` has four GPU-accelerated subcommands, each answering a
different question and invoking a different CUDA kernel. They share
a common runtime (pool machine + rewrite framework); the kernels
differ only in what they emit.

| Subcommand    | Question answered                                          | Kernel image                         | Notes |
|---------------|------------------------------------------------------------|--------------------------------------|-------|
| `search`      | For each K, list trees evaluating to target                | `kernel_search.cubin`                | Catalan×assignments grid, baseline |
| `pilot`       | Cardinality `|R(K)|` of distinct canonical forms           | `kernel_pilot.cubin` / `kernel_tt_pilot.cubin` | Per-thread 128-bit FNV-1a, host dedup |
| `frontier`    | Build `R_k` for `k ∈ [1, max_k]` and find first-K for target | `kernel_frontier.cubin` / `kernel_tt_frontier.cubin` | Layer-by-layer arity-specific join DP |
| `equiv-audit` | Which frontier forms would egglog merge?                   | `kernel_frontier.cubin` then host egglog | Lower-bounds the kernel's theory incompleteness |

Kernel source files live in `crates/gpu-search/src/`; launchers are
`launch_{rewrite,pilot,frontier}.rs` + the host-side `equiv_audit.rs`.
`crates/gpu-search/src/lib.rs` has the full file layout, the module
visibility table, and a fingerprint-contract summary.

### When to use which

- **`search <max_k> <target>`** — the original use case: prove a
  K-minimal tree exists for `target`. Fast; every hit is exact (no FP
  verification needed).
- **`pilot --base eml --k-list 3,5,7,9,11`** — diagnostic. Reports
  `|R(K)|` per K to decide whether a size-layered enumeration is
  tractable (low millions) or intractable (hundreds of millions).
  TT is also wired through `--base tt`; valid TT K values satisfy
  `K = 3*n + 1`.
- **`frontier <target> --max-k 17 --base eml`** — build every `R_k` layer up to
  `max_k` and report the smallest K at which `target` appears. The
  frontier's output is retained in host memory and can be walked by
  downstream tools. TT is also wired through `--base tt`; valid TT K
  values satisfy `K = 3*n + 1`. The `memory` and `ext` drivers both
  support EML and TT; build with `--features candidate-ext` to expose
  `--driver ext`.
- **`equiv-audit --max-k 11`** — runs `frontier` then egglog-reduces
  every form in every layer through the generated kernel-rule oracle.
  Reports "missed merges" — structurally-distinct GPU canonical forms
  that egglog proves equal. Use to find weaknesses in the kernel's
  rewrite theory. EML uses `bases/eml/kernel_rules.egg`; TT uses
  `bases/tt/rules.egg`. OOM-prone: layers
  exceeding `--max-audit-size` (default 10k) are skipped and reported.
  Pass `--tiers` to run an additional faithful-only pass and report how
  many extra merges require `kernel-approximate` rules; this roughly
  doubles host egglog work for audited layers.

### Kernel image overrides

`build.rs` emits both PTX and exact-arch CUBIN for every kernel. Runtime
launchers load the embedded CUBIN by default so normal runs do not pay
CUDA driver's PTX JIT cost. Each launcher also honours a
launcher-specific `KERNEL_CUBIN_*` env var for testing an assembled
image, and a `KERNEL_PTX_*` env var for rapid source-level debugging:

```bash
export KERNEL_CUBIN_SEARCH=/tmp/my_search.cubin
# or KERNEL_CUBIN_TT_SEARCH, KERNEL_CUBIN_PILOT, KERNEL_CUBIN_TT_PILOT,
# KERNEL_CUBIN_FRONTIER, KERNEL_CUBIN_TT_FRONTIER, KERNEL_CUBIN_SCATTER

export KERNEL_PTX_SEARCH=/tmp/my_search.ptx  # debug-only: driver JITs PTX
```

Compile a single kernel manually:

```bash
cd crates/gpu-search && nvcc -ptx -arch=sm_89 -O3 -lineinfo -std=c++20 \
    --expt-relaxed-constexpr --extra-device-vectorization \
    -Xptxas --allow-expensive-optimizations=true \
    -o /tmp/my_search.ptx src/kernel_search.cu
ptxas -arch=sm_89 -lineinfo --allow-expensive-optimizations=true \
    -o /tmp/my_search.cubin /tmp/my_search.ptx
```

Integration tests read PTX/CUBIN paths via build-script env vars
(`GPU_SEARCH_KERNEL_{SEARCH,TT_SEARCH,PILOT,TT_PILOT,FRONTIER,TT_FRONTIER,SCATTER}_{PTX,CUBIN}`);
those point at the compiled artifacts for this build's feature set.

## Survey regeneration

```
nix develop --command -- cargo run --release -p rewrite-tools -- survey \
    --target cpu --out survey/cost_models.json

nix develop .#cuda --command -- cargo run --release -p rewrite-tools -- survey \
    --target gpu --gpu-arch sm_89 --out survey/cost_models.json
```

## Profiling and benchmarking

### perf (sampling profiler — what's slow NOW)

```bash
# Overview: hardware counters
perf stat -e cycles,instructions,cache-references,cache-misses,branches,branch-misses \
    cargo run --release -p tree-search -- search 17 mul

# Detailed: sampling profile with call graph
perf record -g --call-graph dwarf -F 499 -o /tmp/perf.data \
    cargo run --release -p tree-search -- search 17 mul

# Analysis: self-time by function
perf report --no-children --stdio -i /tmp/perf.data --percent-limit 0.5

# For source-level annotation, build with debug info:
CARGO_PROFILE_RELEASE_DEBUG=2 cargo build --release -p tree-search
```

Key lessons from profiling this codebase:
- perf stat first: check IPC (>2 = good), cache miss rate, branch misses
- perf report --no-children: self-time matters more than inclusive time
- SipHash (Rust default HashMap) was 78% of CPU in the search hot path — switching
  to FxHash gave 2.5x; replacing HashMap with linear-scan arrays gave another 1.6x

### gungraun (instruction-level analysis — WHERE to optimize)

Requires: `cargo install gungraun-runner` (needs valgrind, provided by the
default nix shell; `.#cuda` intentionally does not include valgrind)

```bash
# Run benchmarks (measures exact instruction counts via callgrind)
nix develop --command bash -lc 'PATH="$HOME/.cargo/bin:$PATH" cargo bench -p tree-search'

# Detailed source annotation of a specific benchmark
callgrind_annotate --auto=yes \
    target/gungraun/tree-search/search_bench/hot_path/<bench>/callgrind.<bench>.out
```

gungraun provides deterministic, noise-free instruction counts. Use it to:
1. **Identify optimization targets**: the annotation shows instruction count per
   source line and per function, including library code (hashbrown, core::hash).
2. **Verify optimizations worked**: re-run after changes, gungraun shows exact
   percentage change per benchmark.
3. **Detect regressions**: any commit that increases instruction count will show
   as a regression in the gungraun output.

Benchmarks are in `crates/search/benches/search_bench.rs`. Current baselines:
- `bench_hot_path_match`: 3,587 instructions (K=17 tree, matching eval)
- `bench_hot_path_nonmatch`: 2,188 instructions (K=9 tree, non-matching)
- `bench_intern_8`: 1,875 instructions (8 intern calls)

### ncu (GPU kernel profiling — CUDA bottleneck analysis)

Requires: `nix develop .#cuda` (provides `nsight_compute` / `ncu`)

**Automated workflow** — use the `bench` subcommand:

```bash
# Build first
CUDA_ARCH=sm_89 cargo build --release -p tree-search --features gpu

# Full benchmark: 3 wall-clock runs + ncu profile + formatted metrics table
target/release/tree-search bench mul --max-k 17 --runs 3

# TT uses the same bench harness. Valid TT K values satisfy K = 3*n + 1.
target/release/tree-search bench mul --base tt --max-k 13 --runs 3

# Save report for later comparison
target/release/tree-search bench mul --max-k 17 --runs 3 --report /tmp/baseline

# Compare against a saved baseline
target/release/tree-search bench mul --max-k 17 --runs 3 --baseline /tmp/baseline.ncu-rep

# Wall-clock only (skip ncu profiling)
target/release/tree-search bench mul --max-k 17 --runs 5 --no-profile

# Quick CUDA-only compile + assemble check (no cargo rebuild, ~11s)
# Kernels are split across source files — check each one as needed:
cd crates/gpu-search && nvcc -ptx -arch=sm_89 -O3 -lineinfo -std=c++20 \
    --expt-relaxed-constexpr --extra-device-vectorization \
    -Xptxas --allow-expensive-optimizations=true \
    -o /tmp/test_kernel_search.ptx src/kernel_search.cu
ptxas -arch=sm_89 -lineinfo --allow-expensive-optimizations=true \
    -o /tmp/test_kernel_search.cubin /tmp/test_kernel_search.ptx
# likewise src/kernel_tt.cu, src/kernel_pilot.cu, src/kernel_tt_pilot.cu,
# src/kernel_frontier_ep.cu, src/kernel_tt_frontier_ep.cu, and src/kernel_scatter_ep.cu
```

The bench subcommand outputs a formatted table of key ncu metrics:
Duration, IPC, Memory Throughput, L1/L2 hit rates, Warp Cycles Per
Instruction, Active Threads Per Warp, Registers Per Thread, and Occupancy.

`tree-search bench` supports `--base eml` and `--base tt` for
`search`, `pilot`, and `frontier`. The Scheme A diagnostic kernel is
EML-only; use `--base eml --kernel frontier-scheme-a`.

**Scatter experiments are separate.** `tree-search bench` only knows
about `search`, `pilot`, `frontier`, and `frontier-scheme-a`. The
radix-partitioning scatter kernels are profiled through
`cargo test --release -p gpu-search --test bench_scatter` plus an
external `ncu --kernel-name scatter_kernel_* ...` invocation; see
`docs/research/radix_partitioning.md` §10 E2.

**Scheme A diagnostic (§7 Exp 3)** — collects the register /
local-memory / output-bandwidth diff between the 128-bit baseline
frontier kernel and the Scheme A 64-bit variant, then classifies
the outcome (A/B/C/D/E per `docs/research/smaller_fingerprints.md`
§7 Exp 3). Requires the `scheme-a` feature everywhere in the build
chain because the Scheme A frontier kernel (`frontier_join_kernel_binary_scheme_a`)
only exists in `--features scheme-a` kernel images.

```bash
# 1. Collect the 128-bit baseline — default features (no scheme-a).
CUDA_ARCH=sm_89 cargo build --release -p tree-search --features gpu
target/release/tree-search bench mul --max-k 17 --runs 3 \
    --kernel frontier --report /tmp/baseline_frontier

# 2. Rebuild with scheme-a and run the diagnostic against the baseline.
CUDA_ARCH=sm_89 cargo build --release -p tree-search --features scheme-a
target/release/tree-search bench mul --max-k 17 --runs 3 \
    --kernel frontier-scheme-a \
    --baseline /tmp/baseline_frontier.ncu-rep \
    --report /tmp/scheme_a_frontier

# (Optional) profile the pilot kernel under Scheme A to separate
# the pilot 2× / frontier 28% recovery claims. The pilot kernel
# name does not change under scheme-a; the feature flag alone
# switches the kernel's internal SCHEME_A conditional path.
target/release/tree-search bench mul --max-k 17 --runs 3 --kernel pilot \
    --baseline /tmp/baseline_pilot.ncu-rep --report /tmp/scheme_a_pilot
```

The diagnostic table reports `launch__registers_per_thread`,
`launch__local_memory_per_thread_bytes`, `smsp__inst_executed_op_{ldl,stl}.sum`,
`smsp__{pipe_tensor_cycles_active,issue_active}.avg.pct_of_peak_sustained_elapsed`,
and `lts__t_bytes_op_write.sum.per_second`; the classifier names
one of (A) register-pressure, (B) local-memory, (C) both,
(D) output-bandwidth, or (E) no-recovery. Validate each metric name
with `ncu --query-metrics | grep <name>` if the toolkit version
differs — names drift between CUDA releases.

**Manual ncu** — for custom analysis beyond what `bench` extracts:

```bash
# Profile the K=17 launch (9th kernel, skip 8).
# Batched kernel: one launch per K, K=1,3,5,...,17 → skip 8.
ncu --target-processes application-only \
    --kernel-name-base function \
    --kernel-name search_kernel_rewrite_vars2_batched \
    --launch-skip 8 --launch-count 1 \
    --set full \
    -f -o /tmp/eml_mul_k17 \
    target/release/tree-search search 17 mul --base eml --gpu

# Profile TT K=13 (5th valid launch: K=1,4,7,10,13 -> skip 4).
ncu --target-processes application-only \
    --kernel-name-base function \
    --kernel-name search_kernel_tt_vars2_batched \
    --launch-skip 4 --launch-count 1 \
    --set full \
    -f -o /tmp/tt_mul_k13 \
    target/release/tree-search search 13 mul --base tt --gpu

# View full report
ncu --import /tmp/eml_mul_k17.ncu-rep --details-all

# Export CSV for custom analysis
ncu --import /tmp/eml_mul_k17.ncu-rep --csv --page details > details.csv
```

Known profile (K=17 mul, sm_89, `search_kernel_rewrite_vars2_batched`):
- 2026-04-30 spot-check: Duration: 80.20ms, IPC: 2.75,
  Registers: 40, Occupancy: 82.06%
- Historical profile: Duration: ~77ms, IPC: 2.77, Registers: 38,
  Occupancy: 82%
- L1 hit rate: 74%, L2 hit rate: 100%, local load coalescing: 1.2/32
- Top stall: L1TEX scoreboard (4.9 cycles)
- Bottleneck: local memory access patterns from the per-thread State
  struct (~620B pool + continuation stack in local memory)

### When to use which tool

| Question | Tool |
|----------|------|
| What's the bottleneck function? | `perf record` + `perf report` |
| Is this code cache-bound or compute-bound? | `perf stat` (check IPC, cache misses) |
| How many instructions does this function take? | gungraun (`cargo bench`) |
| Did this commit make the hot path slower? | gungraun (compare before/after) |
| Where exactly in this function are cycles spent? | `callgrind_annotate` on gungraun output |
| Is this optimization worth pursuing? | gungraun (measure instructions, calculate % of hot path) |
| What's the GPU kernel bottleneck? | `ncu --set full` (check stalls, occupancy, memory) |
| Is the GPU kernel memory or compute bound? | `ncu` Speed of Light section |
| How efficient are GPU memory accesses? | `ncu` Memory Workload Analysis (sector utilization) |

### Optimization history (search, mul K≤17)

| Change | Wall clock | Speedup | How identified |
|--------|-----------|---------|----------------|
| Original | 24.3s | 1.0x | baseline |
| + ExprDag reuse + stack leaves | 16.1s | 1.5x | allocation profiling |
| + Undef early termination | 12.8s | 1.9x | domain knowledge |
| + Hoisted leaf kinds | 12.4s | 2.0x | code review |
| + Thread-local DAG (Rayon fold) | 12.0s | 2.0x | allocation profiling |
| + FxHashMap (replace SipHash) | 4.87s | 5.0x | perf: 78% in SipHash |
| + Linear-scan intern (replace HashMap) | 3.12s | 7.8x | gungraun: 58% in intern |

### E-graph stats (reduce pipeline)

Set `EGRAPH_STATS=1` to see e-graph size at each phase boundary:
```bash
echo '(EML (Var 0) (Var 1))' | EGRAPH_STATS=1 cargo run --release -p rewrite-tools -- reduce \
    --rules bases/reduce_common.egg bases/reduce_herbie_safe.egg bases/eml/rules.egg
```

This is the legacy/custom Herbie-style reducer. It is useful for experiments
with the old `EML`/`Log` datatype and Herbie-derived rules, but it is not the
default `tree-search generate` reduction path.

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
with scoped assertions. Similarly, `exp(ln(x)) = x` needs `(positive x)`.

**`One = Exp($Zero)` causes cascading re-matches.** The rule
`Exp($Zero) → One` (reduce_common.egg) merges One into an Exp e-class.
Then `Div(One, Exp(x))` matches `Div(Exp(a), Exp(b))`, producing
`Exp(Sub($Zero, x)) = Exp(Neg(x))`. Each new Exp node can pair with every
other via `Mul(Exp,Exp)` → O(n²) matches. Fix: `:subsume` on `Div(Exp(a), Exp(b))`
prevents re-matching (safe: Div nodes aren't preferred over collapsed Exp(Sub)).

**`:subsume` affects extraction.** Subsumed e-nodes are skipped during cost
computation. `Div(Exp(a), Exp(b)) :subsume` is safe because `Exp(Sub(a,b))`
is always cheaper. BUT `Mul(Exp(a), Exp(b)) :subsume` is NOT safe — it hides
`Mul(x,y)` from extraction when `x = Exp(Log(x))` (via lowering).

**Div distribution cascades through lowering.** `Div(Sub(a,b), c) →
Sub(Div(a,c), Div(b,c))` creates new Div nodes. Lowering converts each to
`Exp(Sub(Log(...), Log(...)))`. The new Exp nodes create more Sub/Add nodes
→ more Div targets → cascade. Fix: phase-separated scheduling.

### Phase-separated scheduling (reduce pipeline)

The reduce pipeline uses a 3-phase schedule (egglog_runner.rs) to prevent
the arith→lower cascade:

- **Phase 1** (5 iter): `arith` + `simplify` + `explore`. NO lowering.
  Term-growing rules (Div distribution, 1/(b/a)) run here. NOTE: simplify
  DOES create Exp/Log from EML expansion and hyp definitions — the key
  invariant is that without lowering, arith's new Divs stay as Divs.

- **Phase 2** (up to 10 iter, convergence): `lower` + `analysis` + `collapse`.
  Converts arithmetic to Exp/Log. Runs until no updates.

- **Phase 3** (3 iter): `simplify` + `collapse` + `explore`. NO lowering,
  NO arith. The 3-iteration limit prevents superlinear e-graph growth
  (measured: 113→499 at 3 iters vs 113→59K at 10 iters for a complex expr).

**Ruleset assignment**: Rules that create new Div nodes from non-Div patterns
go in `arith`. Everything else goes in `simplify`. The `collapse` ruleset has
guarded log collapse (`(positive a)(positive b)`). The `explore` ruleset has
bounded commutativity/associativity.

**Guard policy**: `exp(ln(x))=x` guarded by `(positive x)`. `ln(exp(x))=x`
guarded by `(principal-strip x)` in reduce_common.egg only. Log splitting
(Log(Mul)→Add(Log,Log)) unguarded — sound for positive reals. Log collapse
(reverse) guarded.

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

- `crates/dag/` — expr-dag library (ExprDag normalization, egglog runner, cost models)
- `crates/search/` — tree-search binary (K-minimal search, generate pipeline)
  - `benches/search_bench.rs` — gungraun benchmarks for the search hot path
- `crates/tools/` — rewrite-tools binary with subcommands: reduce, smoke
- `bases/reduce_common.egg` — legacy/custom Herbie-style reducer infrastructure
- `bases/reduce_herbie_safe.egg` — legacy/custom Herbie-derived rewrite rules
- `bases/eml/rules.egg` — legacy/custom EML-specific lowering (Sub(Exp,Log)↔EML)
- `bases/eml/kernel_rules.egg` — generated EML kernel-rule oracle for `generate` and `equiv-audit`
- `bases/tt/rules.egg` — generated TT kernel-rule oracle for `generate` and `equiv-audit`
- `bases/eml/layers/` — layer files for smoke testing (NOT used by reduce pipeline)
- `bases/experimental/` — prototypes (Lift stratification, delayed union) + FINDINGS.md
- `survey/` — normalized JSON cost-model artifact and survey metadata
- `flake.nix` — Nix dev environment (cargo, rustc, gcc, valgrind, qcachegrind)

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

## Research briefs (`docs/research/`)

Four long-form briefs cover how to push the frontier-DP driver past
K=17 where the canonical-form registry, witness arena, and kernel
output collectively exceed the target host's 94 GB RAM:

- `streaming_frontier.md` — range-partitioned external merge sort
  (Candidate A) + alternatives (UVM, sparse-indexing, LSM-SSTables)
- `smaller_fingerprints.md` — Scheme A (64-bit fp + witness recheck)
  as the storage-reduction primary path
- `radix_partitioning.md` — P=256 partitioning by `fp_hi >> 56`,
  scatter kernel, per-partition streaming
- `witness_arena_streaming.md` — compression + bit-packing +
  shared-suffix trie alternatives for the witness bytecode arena

Each brief has a §Measurement plan / §Experiments section with
experiments (E1-E6 style) + explicit acceptance criteria.

### `STATUS.md` — the index of pending work

**`docs/research/STATUS.md` is the source of truth for "what's
pending"** across the four briefs. It consolidates:

1. Known bugs (shipping code that compiles but is known-broken,
   with file pointers + test gate + fix-effort estimate)
2. Pending measurements grouped by blocker (hardware /
   implementation / design / quick-wins)
3. Per-doc status tables keyed on experiment ID
   (MEASURED / BLOCKED / PENDING + the specific blocker)
4. A "done milestone" section listing the ~4 criteria that
   together close the major pending work

**Always consult STATUS.md before starting research-brief work.**
It tells you what's already measured, what's blocked, and what
quick wins are available.

### Bookkeeping rules

When working on any research-brief experiment, update the relevant
files in this order:

1. **Run the measurement / land the fix.** Commit the code,
   harness, or data.
2. **Add a `#### MEASURED — YYYY-MM-DD, <hardware>` block**
   under the matching §Experiment section in the relevant brief.
   Include: measured values, acceptance-criteria verdict,
   implications for upstream sections, and bench file location
   for reproduction. Don't retroactively edit the original
   "**Setup.**" / "**Acceptance criteria.**" paragraphs — they
   are the hypothesis of record.
3. **Flip the corresponding row in `STATUS.md` §3** from
   BLOCKED/PENDING to MEASURED. If the measurement resolves a
   blocker, also remove that blocker from §2.
4. **If the measurement unblocks other experiments**, update
   STATUS.md §2 to reflect the new dependency graph. Example:
   fixing the Scheme A pool-mirror recheck (bug #1) unblocks
   Exp 2, Exp 3, and 6.E simultaneously — edit all four rows.
5. **If the measurement contradicts a brief's Recommendation**,
   add a `SUPERSEDED by §N MEASURED on YYYY-MM-DD` banner at
   the top of the affected Recommendation section. Don't
   silently rewrite the Recommendation — the contradiction
   itself is historical signal.
6. **If you find a new bug** (shipping code that compiles but
   misbehaves), add a row to STATUS.md §1 with file pointer +
   test gate + fix effort. Prefer gating with `#[should_panic]`
   or `#[ignore]` + explanatory doc comment over letting the
   bug rot silently.
7. **Do NOT add numbers to a brief without a `MEASURED` label.**
   Projections must carry `(UNMEASURED)` or `(projection, X×)`.
   Mixing measured + projected values in the same table without
   labels caused most of the doc churn in earlier sessions.

### Cross-doc consistency anchors

These values are cross-referenced across the four briefs; when
any of them gets re-measured or superseded, propagate the change
everywhere:

- `|R_17| = 9.14×10⁷` (measured 2026-04-22) — the only `|R_k|`
  specific value that should appear in any brief. Do NOT cite
  `|R_k|` for k ∈ {7, 9, 11, 13, 15}; earlier drafts did and the
  numbers turned out to be wrong.
- u128 rayon sort throughput: `4.42 GB/s` on the target i9-13900K + DDR5
- u128 FNV-1a birthday-collision rate: `~1.5×10⁻²¹` at K=19
  (`N²/2¹²⁹`, where the formula is the standard birthday bound,
  NOT `N²/2¹³⁰` which earlier drafts used)
- Expected 64-bit collision pairs (Scheme A): `~0.03` K=19 /
  `~2.7` K=21 / `~270` K=23 — also from the standard birthday
  bound. Earlier drafts mis-applied `N²/2⁶⁵` as a per-form hit
  rate; it's a total-pair count across the run
- Host RAM budget: 94 GB (not 128 GB; the target host has less
  headroom than early projections assumed)
- Partition count: `P = 256` for K ≥ 19
- Kernel output width: `18 B/pair` (fp_lo + fp_hi + valid +
  form_class)
- Witness arena zstd-3 compression ratio: `3.24×` (measured;
  near entropy knee for the 5-symbol alphabet)
- Subtree-sharing density at K=13/15/17: `100.00% EXACT` (per
  frontier construction, not a statistical claim)

When a new measurement invalidates one of these anchors, update
all four briefs + STATUS.md + this CLAUDE.md section in the same
commit. The anchor list is small enough to keep in sync by hand.
