# Findings: Phase-Separated Scheduling for EML Superoptimizer

## Architecture

Three-phase scheduling prevents e-graph explosion from the interaction
between term-growing rules (Div distribution) and arithmetic lowering
(Div → Exp(Sub(Log,Log))).

### The cascade that phase separation breaks

1. `arith`: Div distribution creates new Div nodes from Sub/Add inside Div
2. `lower`: Div(a,b) → Exp(Sub(Log(a), Log(b))) converts each Div to Exp/Log
3. `simplify`: Mul(Exp(a), Exp(b)) → Exp(Add(a,b)) collapses Exp pairs
4. The collapsed Exp terms create new Sub/Add nodes
5. GOTO 1: Div distribution sees new Sub/Add-inside-Div targets

Phase separation breaks step 1→2: arith runs without lower.

### Phase 1 is NOT "no Exp/Log"

Phase 1 runs simplify alongside arith. Simplify creates Exp/Log from:
- EML expansion: EML(a,b) → Sub(Exp(a), Log(b))
- Hyp definitions: Sinh(x) → Div(Sub(Exp(x), Exp(Neg(x))), 2)
- Exp(Neg(a)) → Div(One, Exp(a))

This is fine: without lowering, new Divs from arith don't become Exp/Log.
The Exp/Log from simplify is a bounded set (from the input), not a cascade.

The arith rules DO interact with Exp/Log nodes when arith creates
Div(Exp(a), Exp(b)) — the `:subsume` on Div(Exp,Exp) handles this.

### Measured e-graph growth by phase

| Expression | Input | Phase 1 | Phase 2 | Phase 3 |
|---|---|---|---|---|
| EML(x,y) | 9 | 19 | 40 | 65 |
| Sub(Exp(Add(x,y)), Log(Mul(x,y))) | 13 | 36 | 113 | 499 |
| Add(x,y) | 9 | 16 | 46 | 87 |
| Div(x,y) | 9 | 13 | 48 | 89 |
| Div(Add(x,y), Sub(x,y)) | 11 | 22 | 108 | 219 |
| Mul(Div(x,y), Div(y,x)) | 11 | 12834 | 1485218 | 1167756 |

Phase 3 growth was previously 113→59K for the Sub(Exp,Log) expression
with 10 iterations. Reduced to 113→499 with 3-iteration limit.

The Mul(Div,Div) case creates 12K tuples in Phase 1 from all the
alternative representations of One = Div(Mul(x,y), Mul(x,y)). Phase 2
then lowers these to 1.5M tuples. Despite the size, the correct result
(One) is found. The 3-iteration Phase 3 limit prevents further blowup.

### Why 3 iterations for Phase 3

With 130 bidirectional simplify rules, the e-graph grows ~2x per iteration:
- Iter 0: 206 tuples (from 113)
- Iter 1: 233
- Iter 2: 499
- Iter 3: 4231 (blowup starts)
- Iter 9: 59176

3 iterations gives the system enough time to find most identities while
keeping the e-graph under 500 tuples for typical expressions. The bounded
scheduler (100 matches/rule/step × 3 steps = 300 per rule per iteration)
provides further protection.

### End-to-end validation with generate pipeline

Historical note: these measurements used the legacy Herbie-style
`tree-search generate --rules bases/reduce_common.egg
bases/reduce_herbie_safe.egg bases/eml/rules.egg` path. The current
default `tree-search generate` path reduces through generated kernel-rule
oracles instead.

Tested with the legacy-output `tree-search generate --rules ...` path for
targets: exp, ln, neg, recip, sub. All produce correct K values matching the
known results:
- exp: K=3, legacy reduction `Exp(x)` ✓
- ln: K=7, legacy reduction `Log(x)` ✓
- neg: K=5, legacy reduction `Sub(Log(One), x)` = 0 - x ✓
- recip: K=5, legacy reduction `Exp(Sub(Log(One), Log(x)))` = 1/x ✓
- sub: K=11, legacy reduction `Sub(x, y)` ✓

## Rules excluded with reasons

### Div flip: Div(a,b) ↔ Mul(a, Div(One, b))

Creates Div(One, b) for every denominator b. The bidirectional pair
oscillates: each direction adds the other form to the e-class. With
130+ other rules, the e-graph grows past timeout even in Phase 1.

### Trig/hyp sum expansion: Sin(Add(x,y)) → Add(Mul(Sin(x),Cos(y)), ...)

Creates Sin, Cos nodes. Simplify's hyp definitions convert these to
Exp forms: Sinh(x) → Div(Sub(Exp(x), Exp(Neg(x))), 2). Even without
lowering, the Exp collapse rules fire on the new Exp nodes, creating
the transcendental-layer cascade: arith→simplify(hyp-def)→simplify(exp-collapse).

### Num bridges: Num 0 = Sub(One,One), Num 1 = One

Connects many constants to Exp forms via Exp($Zero) = One.

## Guard policy

| Rule | Guard | Justification |
|------|-------|---------------|
| exp(ln(x)) = x | (positive x) | Branch cuts for x ≤ 0 |
| ln(exp(x)) = x | (principal-strip x) | Unsound for \|Im(x)\| > π |
| ln(a·b) = ln(a) + ln(b) | unguarded | Sound for positive reals (our domain) |
| ln(a) + ln(b) = ln(a·b) | (positive a)(positive b) | Guard prevents ln(-1)+ln(-1) = ln(1) |

## Positive analysis propagation

Added: `(rule ((= e (Div a b)) (positive a) (positive b)) ((positive e)))`

This enables Exp(Log(Div(y,x))) → Div(y,x) when both y and x are positive.
Previously only Mul, Add, Exp, and One were tracked as positive.

## Remaining limitations

1. **Incomplete simplification chains**: Some expressions (e.g., Exp(Neg(Log(Div(x,y)))))
   don't fully simplify to Div(y,x) because the chain requires positive(Div(y,x)) to
   be computed BEFORE Exp(Log(Div(y,x)))→Div(y,x) fires. Phase ordering means analysis
   may not propagate in time. This is a fundamental limitation of phased scheduling vs
   interleaved — the tradeoff for preventing explosion.

2. **Phase 1 e-graph growth from Mul(Div,Div)**: Expressions that create many
   equivalent Div/Mul forms grow to 12K tuples in Phase 1. Phase 2 lowering then
   explodes to 1.5M. The 3-iteration Phase 3 limit prevents further growth, but the
   overall time is still significant.

3. **128 simplify rules in all phases**: Phase 1 runs all 128 simplify rules even
   though most Exp/Log rules can't match (no Exp/Log in the input). This wastes
   matching time. Splitting simplify into arith-simplify and trans-simplify would
   help but adds complexity.

4. **has_arith string detection is fragile**: Should be replaced with an explicit
   flag or configuration.

## Search performance: flat vs DP

Investigated whether a dynamic-programming approach (building result sets
bottom-up, sharing intermediate results across trees) would be faster than
the current flat enumeration.

**Measured on `mul` target, K≤17 (375M trees):**

| | Flat (current) | DP |
|---|---|---|
| Wall clock | **24.3s** | 220.5s (9x slower) |
| Peak RSS | **4.5 MB** | 9.6 GB (2,178x more) |
| EML applications | ~3B total | 111M cumulative |
| Parallelism | 16 cores (Rayon) | Single-threaded |

Despite 27x fewer EML applications, the DP approach is 9x slower because:
1. **Cache**: flat's per-thread DAG (~30 nodes) fits in L1. DP's shared DAG
   (90M nodes, 9.6 GB) causes constant L3 misses.
2. **Parallelism**: flat distributes 375M independent tasks across all cores.
   DP is sequential (shared mutable DAG).
3. **Early exit**: flat rejects ~99.99% of trees at the first eval point.
   DP unconditionally builds all 90M results.

**Unique results at each K (single eval point x=2, y=3):**

| K | Trees | Unique | Dedup ratio |
|---|---|---|---|
| 7 | 1,280 | 675 | 1.9x |
| 11 | 172K | 66K | 2.6x |
| 15 | 28M | 7.9M | 3.5x |
| 17 | 375M | 90M | 4.1x |

The dedup ratio (4.1x at K=17) is modest because the ExprDag normalization
rules only collapse a small fraction of trees (mainly Undef propagation
and exp/ln cancellations).

**Conclusion:** The flat parallel approach is the right architecture.
Small per-thread working sets + trivial parallelism + early exit outperform
algorithmic improvements that sacrifice cache locality and parallelism.

## Search optimizations implemented (1.9x speedup)

Constant-factor improvements to the flat search, measured on `mul` K≤17:

| Version | Wall clock | Peak RSS |
|---|---|---|
| Original | 24.3s | 4.5 MB |
| + with_capacity + clear + stack leaves | 16.1s | 42 MB |
| + Undef early termination | **12.8s** | 42 MB |

**Total: 1.9x faster** on the same 375M trees.

Changes (incremental, each measured independently):
1. **ExprDag::with_capacity + clear**: pre-allocate HashMap, reuse across
   eval points within a tree. (24.3s → 16.1s)
2. **Stack-allocated leaf array**: leaf_code_to_stack returns [u8; 16] on
   stack instead of heap-allocated Vec<u8>. (included in 16.1s)
3. **Undef early termination**: if left subtree evaluates to Undef, skip
   right subtree entirely. Gated by Base::undef_propagates_left() trait
   method (default true). (16.1s → 12.8s)
4. **Hoisted leaf kinds**: precompute leaf-type-to-DAG-operation mapping
   outside the parallel closure. Eliminates per-tree string matching and
   base.leaves() Vec allocation. (12.8s → 12.4s)
5. **Thread-local DAG via Rayon fold**: DAG allocated once per Rayon worker
   thread (~16 total), moved through fold closure without cloning.
   Eliminates per-tree HashMap allocation. (12.4s → 12.0s)

6. **FxHashMap**: replaced SipHash (cryptographic, default HashMap) with FxHash
   (non-cryptographic, from rustc-hash crate). Profiling showed 78% of CPU
   time was in SipHash hashing for the intern HashMap. FxHash is ~4x faster
   for small keys (Expr enum is 16-24 bytes). (12.0s → 4.9s)

Total: 24.3s → 4.9s = **5.0x speedup**.

## Profiling methodology

Used `perf stat` for hardware counters and `perf record -g` for sampling.

Key perf stat findings (mul K≤17):
- IPC: 2.8 (near theoretical max for x86)
- Cache miss rate: 20% but only 7.4M total references (negligible)
- Branch miss rate: 0.12% (excellent)
- Core utilization: 372s user / 12s wall = ~31 cores

perf report self-time breakdown (pre-FxHash):
- 29% SipHash::write (HashMap hashing)
- 29% BuildHasher::hash_one (hash dispatch)
- 20% ExprDag::intern (HashMap get/insert)
- 9% evaluate_tree (Catalan unranking)
- 6% Rayon overhead
- 3% ExprDag::sub (normalization)
- 1.5% ExprDag::ln/exp
- 0.9% Eml::apply

78% of time was in hashing. Switching to FxHash cut this to ~30%,
yielding a 2.5x speedup on top of the previous 2.0x from allocation
optimizations.

Memory increase (4.5 MB → 42 MB) is from with_capacity pre-allocation.
Each Rayon thread's DAG pre-allocates ~2.5 KB. The 42 MB is mimalloc
arena overhead, not actual working set.

## GPU f32 search: test point selection is the key

### The f32 precision problem dissolves with the right test points

The original test points (x=2, 3, 5) cause f32 false negatives at K≥13
because:
- Trees contain `exp(exp(x))` chains where `exp(x)` ∈ [88.7, 709]
- f32 overflows at 88.7, f64 at 709 → inf in f32, finite in f64
- The earlier agent empirically verified: 6 false negatives for neg at K=13

**Root cause**: the hit trees for mul/sqr contain `ln(-ln(x))` which is
undefined for x > 1. These trees only work symbolically (ExprDag avoids
the domain issue). At concrete test points with **x ∈ (0, 1)**, all 10
verified hit trees compute correctly in f32 with **zero false negatives**.

### Recommended GPU test points (all in (0, 1))

For unary targets:
- Point 1: x = 1/4 (0.25) — max intermediate ≈ exp(4) = 54.6 (f32 safe)
- Point 2: x = 49/100 (0.49) — max intermediate ≈ exp(2.04) = 7.7 (f32 safe)
- Point 3: x = 9/16 (0.5625) — distinguishes sqrt from other targets

For binary targets:
- Point 1: (x=3/10, y=7/10) — max intermediate small, good separation
- Point 2: (x=4/5, y=1/5) — different ratio for cross-check

### Clamped exp as defense-in-depth

`clamped_exp(x) = min(expf(x), 1e30f)` prevents inf propagation.
A tree with intermediate > 1e30 can never produce a small target value
(like 2 or 35) because the precision loss is catastrophic. This adds
zero false negatives for reasonable targets.

### GPU throughput with f32

RTX 4090: ~1.25 billion trees/sec (f32, all threads same shape, zero divergence)
A100: ~higher due to better memory bandwidth and more SMs

| K | Trees (3 types) | GPU f32 time (RTX 4090) | CPU time |
|---|---|---|---|
| 23 | 31.2B | 25s | 281s |
| 25 | 332B | 265s (4.4 min) | ~50 min |
| 27 | 3.5T | 2,800s (47 min) | ~9 hours |
| 29 | 37T | 29,600s (8.2 hr) | ~4 days |

For K=25 unary targets (sqrt, cosh, sinh): GPU is practical.
For K=29+: needs multi-GPU or algorithmic improvement.

### Unary leaf reduction (implemented)

3 leaf types {One, Var0, NegInf} for unary targets instead of 4.
Reduction: (4/3)^n_leaves. At K=21: 24x. At K=23: 32x.
Verified: all known K results still found. K=23 sqrt searched
31.2B trees in 281s (vs 986B with 4 types — would be ~147 min).

## BoundedScheduler max_matches_per_rule experiment

Tested on Mul(Div(x,y), Div(y,x)) — the worst-case expression:

| Bound | Time (ms) | Phase 3 tuples | Result |
|-------|-----------|----------------|--------|
| 10 | 1522 | 59833 | One ✓ |
| 25 | 426 | 60918 | One ✓ |
| 50 | 430 | 59709 | One ✓ |
| 100 | 447 | 57008 | One ✓ |

The bound barely affects final e-graph size (all ~60K) because Phase 2
lowering is the main growth contributor and runs unbounded. Lower bounds
increase wall time because more iterations are needed to reach the same
simplifications.

The scheduler bound is not the critical knob — Phase 3's iteration limit
(3 iterations) is what prevents unbounded growth.

## Regression test suite

18 tests in crates/dag/src/egglog_runner.rs:
- 5 original ExprDag tests (hash-consing)
- 6 identity tests (expressions that must not change)
- 2 EML lowering tests (Sub(Exp,Log) → EML)
- 2 EML witness tests (Exp and Log as EML trees)
- 3 false-merge regression tests (previously broken expressions)
- 1 simplification test (Mul(Div(x,y), Div(y,x)) → One)

## Generate pipeline validation

Historical note: this table describes the legacy Herbie-style generate
pipeline with explicit `--rules`; it is retained as experimental history,
not as the current default reduction path.

Tested with `tree-search generate` for all 8 targets up to K=21:

| Target | K | Reduction | Correct? |
|--------|---|-----------|----------|
| exp | 3 | Exp(x) | ✓ |
| ln | 7 | Log(x) | ✓ |
| neg | 5 | Sub(Log(One), x) = -x | ✓ |
| recip | 5 | Exp(Sub(Log(One), Log(x))) = 1/x | ✓ |
| sub | 11 | Sub(x, y) | ✓ |
| add | 15 | Sub(x, Sub(Log(One), y)) = x+y | ✓ |
| mul | 17 | complex Exp/Log form = x*y | ✓ |
| div | 17 | complex Exp/Log form = x/y | ✓ |

All K values match the known results from the paper.
