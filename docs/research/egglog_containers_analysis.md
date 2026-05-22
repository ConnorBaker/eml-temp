# Egglog Adversarial Audit — Containers, Rules, and Upstream Capabilities

> **Snapshot disclaimer:** file:line citations in this document reflect
> the v5/v6 multiset-experiment working tree (since reverted). The
> upstream egglog findings and basis-agnostic conclusions remain valid;
> the `kernel_syntax.rs` line numbers and rule counts do not match HEAD.

Status: adversarial review, 2026-05-03. Verifies the prior research note
`docs/research/egglog_containers_analysis.md` against actual source code at
`/home/connorbaker/eml-temp/` and the pinned egglog checkout at
`/home/connorbaker/egglog/`. Prior note treated as a hypothesis to falsify.

## Verified facts

### Eml-temp codebase

- **egglog is pinned to a local path** (`Cargo.toml:11`):
  `egglog = { path = "/home/connorbaker/egglog", default-features = false }`.
  The local checkout is at HEAD `7d6301f7`, post-2.0.0 (CHANGELOG.md
  shows 2.0.0 released 2026-02-11; current `Unreleased` section adds
  `Desugar relations to constructors`).
- **Two rulesets exist, no others** (`crates/dag/src/kernel_syntax.rs:996`):
  `(ruleset kernel-faithful)` and `(ruleset kernel-approximate)`.
  No `analysis` / `lower` / `simplify` / `principal-strip` rulesets are
  declared anywhere in the workspace.
- **Static-tail rule count is 89, not 90.** `wc -l` on
  `crates/dag/src/kernel_syntax.rs` reports 1621 lines and
  `grep -c '(rule '` returns **89** matches across the whole file (entire
  static block plus the dynamically-emitted analysis rules — the static
  tail proper, lines 1059–1181, contains all 89 since the dynamic emit
  uses `(rule ((= e ...)) ((rel e)) :ruleset ...)` strings injected
  before `KERNEL_RULE_STATIC_TAIL` at `kernel_syntax.rs:1042`).
- **Distinct `:name` tags = 70**, not 25. `grep -c ':name'` on
  `kernel_syntax.rs` returns 70. The prior note's "25" appears to count
  only one ruleset × one name; the actual codebase has ~35 unique rule
  names each emitted into both `kernel-faithful` and `kernel-approximate`
  for the rat-sign and is-X analysis fan-out (lines 1077–1084, etc.),
  with the rest single-ruleset.
- **Four commutativity rules at `kernel_syntax.rs:1093-1096`** —
  CONFIRMED. `mul_commutative` (faithful), `mul_commutative_approx`,
  `add_commutative` (faithful), `add_commutative_approx`. The motivating
  comment is at lines 1085–1092.
- **BoundedScheduler 100-match cap** at
  `crates/dag/src/egglog_runner.rs:8-23` (constructor uses
  `max_matches_per_rule: 100` at line 95). Filter is **enumeration order**
  (`for i in 0..self.max_matches_per_rule { matches.choose(i); }`),
  no priority. CONFIRMED.
- **Iteration cap 30** at `egglog_runner.rs:41`: `for _ in 0..30 { ... }`.
  CONFIRMED.
- **DEFAULT_AUDIT_SIZE_LIMIT = 10_000** at
  `crates/gpu-search/src/equiv_audit.rs:75` (decimal underscore literal,
  type `u32`). CONFIRMED.
- **`reduce_kernel` is the single entry point.** Callers, all in-tree:
  `dag/src/egglog_runner.rs:69` (definition + 3 test invocations);
  `crates/search/src/kernel_rules.rs:68` (the `ReductionMode::Kernel`
  arm — used by the `tree-search reduce` and `tree-search generate`
  commands); `crates/gpu-search/src/equiv_audit.rs:376`/`585`/`610`/`950`/
  `981`/`982` (audit + tests); `crates/gpu-search/tests/tt_egglog_rules.rs`
  (six call sites). No other callers.
- **`render_kernel_rules` produces, per basis, a deterministic preamble**
  via `render_kernel_rules_for_vars(self.max_vars())` at
  `kernel_syntax.rs:931-933`. Preamble depends only on `max_vars`; the
  90-entry `KERNEL_RULE_STATIC_TAIL` is shared across EML and TT.
- **`canonicalize_commutative` only sorts 2-arg children**
  (`equiv_audit.rs:540`: `if matches!(head.as_str(), "Add" | "Mul") &&
  children.len() == 2 { children.sort(); }`). CONFIRMED — flat-multi-arg
  Add/Mul outputs would NOT be canonicalized today.
- **No `im-pi-coeff`, no `principal-strip`, no `push`/`pop` in
  shipping code.** `grep -rn 'im-pi-coeff\|principal-strip'` over
  `crates/` and `docs/` only matches the prior research note itself.
  `push`/`pop` matches in `crates/dag/` are all `Vec::push`/`pop`, not
  egglog `(push)`/`(pop)`.
- **No egglog profiling instrumentation.** `grep -rn 'EgglogStats\|RUST_LOG'`
  in `crates/dag/` and `crates/gpu-search/src/equiv_audit.rs` returns
  zero hits. The only stats hook is `EGRAPH_STATS=1` at
  `egglog_runner.rs:62-65`, which prints `egraph.num_tuples()` for the
  whole reduction — not per-rule, not per-iteration.
- **GPU witness is binary by construction**
  (`crates/gpu-search/src/equiv_audit.rs:209-228`). The
  `witness_to_kernel_sexp_for_basis` function pops `arity()` children
  per `OP_BASIS_WITNESS` byte; the basis arity for EML is 2 and for TT
  is 3; both bases produce strict positional binary trees that the
  preamble's `(Mul Expr Expr)` and `(Add Expr Expr)` constructors
  consume. Round-tripping is enforced by the test at
  `equiv_audit.rs:768`.

### Egglog upstream (pinned at `7d6301f7`)

- **`/home/connorbaker/egglog/src/sort/multiset.rs`** is 896 lines, fully
  implemented. Public surface: `MultiSetSort`, `MultiSetContainer`,
  `Presort` impl with `presort_name() == "MultiSet"` (line 42-43).
  Reserved primitives at lines 47-72: `multiset-of`, `multiset-single`,
  `multiset-insert`, `multiset-remove`, `multiset-remove-swapped`,
  `multiset-subtract`, `multiset-subtract-swapped`, `multiset-length`,
  `multiset-contains`, `multiset-not-contains`,
  `multiset-contains-swapped`, `multiset-not-contains-swapped`,
  `multiset-intersection`, `multiset-sum`, `multiset-reset-counts`,
  `multiset-pick-max`, `multiset-count`, `multiset-sum-multisets`,
  `unstable-multiset-{map,filter,filter-not,reduce,fill-index,
  clear-index,flat-map}`. **All container primitives that the blog
  post mentions are upstream and registered by default.**
- **Rebuilding is implemented** (`multiset.rs:11-23`):
  `MultiSetContainer::rebuild_contents` calls
  `rebuilder.rebuild_slice(&mut xs)` when `do_rebuild` is set
  (which is set by `is_eq_container_sort()` at line 138, i.e.,
  whenever the multiset's element type is union-foundable).
- **All five container sorts are auto-registered.**
  `egglog/src/lib.rs:366-371` calls
  `eg.type_info.add_presort::<{Map,Set,Vec,FunctionSort,MultiSet,Pair}Sort>(span!())`.
  No flag, no opt-in: every `EGraph::default()` instance has them.
- **`EGraph::add_scheduler` is `pub`** at
  `egglog/src/scheduler.rs:154`, and `step_rules_with_scheduler`
  at line 167. The codebase uses both already
  (`egglog_runner.rs:36-58, 94-96`).
- **Rust API for container primitives is `pub`.** `add_primitive!`
  is re-exported at `egglog/src/lib.rs:48`. The public test at
  `egglog/src/lib.rs:2199-2222` (`test_user_defined_primitive`)
  registers a custom `InnerProduct` primitive on a `Vec<i64>`
  container in 24 lines — a complete worked example of how to extend.
- **Container test files exist:** `factoring-multisets.egg`,
  `container-rebuild.egg`, `container-fail.egg`, `vec.egg`, `map.egg`,
  `repro-new-backend-python-vec.egg`. The factoring example at
  `egglog/tests/factoring-multisets.egg:70-156` is the literal
  Horner-factor demo from the blog post, with multisets-of-multisets
  driving fold/filter/map/intersect.

## Discrepancies vs prior note

| Claim | Prior note | Actual | Severity |
|---|---|---|---|
| Static-tail rule count | "90 (rule …) forms" (line 99) | **89** matches via `grep -c` | LOW — order of magnitude correct, but the prior note cited a precise number that is off by one |
| Distinct `:name` rules | "25 distinct `:name` rule names" (line 100) | **70** `:name` occurrences (~35 unique × 2 rulesets); even the unique count is closer to 35 than 25 | MEDIUM — the prior note used "25" as the migration-target denominator, so percentages quoted later (e.g., "−4 rule count and a likely −40% e-node growth on the Add/Mul-heavy paths," lines 188-192) are mis-scaled |
| Phased schedule iteration caps | "Phase 1: 5 iters, Phase 2: 10, Phase 3: 3" (cited from `equiv_audit.rs:28-31`) | The docstring at `equiv_audit.rs:28-30` does say this, but **no phased schedule exists in code**. Actual code is `for _ in 0..30` over `step_rules_with_scheduler` for `kernel-faithful` interleaved with `kernel-approximate` — no phases. | HIGH — the docstring is stale. The 5/10/3 caps appear nowhere in `egglog_runner.rs`. The prior note inherited the staleness uncritically. |
| `im-pi-coeff` aspirational | Line 233-237: "not implemented" — verified by grep | CONFIRMED non-existence. The CLAUDE.md "Egglog reference" block IS aspirational/library-style documentation. | NONE — but the prior note correctly diagnoses this; flagging only because the audit re-checked |
| Migration is a "rule-count reduction" | Line 12-13: "a multiset rewrite is a net rule-count reduction" | Actual delta: removing 4 commutativity rules and rewriting ~12 identity/absorber/Rat-fold rules into multiset form. The remaining ~70 rules (Sub, Recip, Ln, Exp, NegInf/PosInf/Undef edge cases) are arity-1 or non-commutative and stay. **Net change ≈ −4 to −7 rules** out of ~89, a 5–8% reduction — small relative to the prior note's tone | MEDIUM — claim is directionally correct but materially overstated |
| Upstream Rust API maturity | Line 296-302: "Concrete blocker — needs a 30-min check against the published `egglog` crate version pinned in `Cargo.toml`" | **Refuted.** The pinned egglog is a local path checkout (not a published crate version), and `MultiSetSort` is fully implemented with 24-primitive surface. No upstream blocker. | HIGH — this was framed as a Phase-1 stop-gate; it doesn't exist |
| Rebuilding is "deferred" with unknown rebuild budget | Lines 254-263: "If rebuilding produces large fanout… The blog post is silent on whether the egglog Rust API exposes a per-step rebuild budget. Without that, we have no way to bound rebuild time even if we keep the rule-match cap." | Refutable: `MultiSetContainer::rebuild_contents` at `multiset.rs:11-23` is a per-container, per-step operation that returns a `bool` (`changed`) and only iterates the container's own elements. It does not cascade to "all parent containers" without a separate union event triggering the next rebuild. The "fanout" risk is bounded by container *size*, not by rule-match count, so the BoundedScheduler is orthogonal to it. | MEDIUM — the prior note's risk framing is overcautious; the actual cost model is element-count proportional, not match-count proportional |
| `BoundedScheduler` is "the actual bottleneck" | Implicit in lines 148-154 + 280-287 | UNVERIFIED. There is **zero profiling** of the audit's egglog work in-tree (`grep` returns nothing). The prior note assumes BoundedScheduler is hot but never measures. | MEDIUM — Phase-1 acceptance criteria (lines 339-345) gate on wall-clock, but no baseline wall-clock has been recorded |
| `canonicalize_commutative` "needs to be rewritten as a generic n-arg flatten-then-sort, roughly +30 LOC" | Lines 273-279 | CONFIRMED — current code at `equiv_audit.rs:540` only sorts when `children.len() == 2`. A multi-arg variant would need a flatten step. The estimate "+30 LOC" is plausible but not verified. | LOW |

## Egglog upstream capabilities you confirmed

These are upstream features available right now without any code changes
to the egglog dependency:

1. **Five built-in container sorts**: `Vec`, `Set`, `Map`, `MultiSet`,
   `Pair`. All registered by default at `egglog/src/lib.rs:366-371`.
2. **`UnstableFn` first-class function values** at
   `egglog/src/sort/fn.rs`. The factoring-multisets test
   (`egglog/tests/factoring-multisets.egg:94-122`) shows how
   `(unstable-fn "name" partial-arg)` partially applies a primitive,
   then composes with `unstable-multiset-{map,filter,reduce,flat-map}`.
3. **MultiSet primitives** (24 total, `multiset.rs:47-72`). The seven
   prefixed `unstable-` are: `unstable-multiset-{map, filter,
   filter-not, reduce, fill-index, clear-index, flat-map}` — the
   higher-order ops that take an `UnstableFn`.
4. **Rebuilding is automatic** — `MultiSetContainer::rebuild_contents`
   re-canonicalizes element values when a union event fires
   (`multiset.rs:11-23`). The user does not need to write rules to
   propagate `union`s through the container.
5. **`add_scheduler` + `step_rules_with_scheduler`** are both `pub`
   (`scheduler.rs:154,167`). The codebase already uses these; swapping
   the BoundedScheduler for a different policy (priority-based,
   fingerprint-aware, etc.) is a 50-line change in
   `egglog_runner.rs`.
6. **`add_primitive` Rust macro is `pub`** (`lib.rs:48`). The test at
   `lib.rs:2199-2222` shows registering a domain-specific operation
   (`InnerProduct` on `Vec<i64>`) in 24 lines. **This is a path to
   bridge GPU kernel intrinsics into egglog directly without going
   through s-expr serialization.**
7. **`(push)` and `(pop)`** are `pub` operations on `EGraph`
   (`lib.rs:628,639`). The prior note's claim that scoped reasoning
   "isn't used today and the tradeoff doesn't apply to us" is true
   today, but unblocking complex-domain reasoning is one fn call away.
8. **Functional dependencies for primitives** — `:merge old`, `:merge new`,
   `:merge (min …)`, `:merge (max …)` are documented at
   `egglog/CHANGELOG.md` (re: low-level optimization for rebuilding,
   #754) and exercised in tests like `factoring-multisets.egg:73-80`
   (`(function get_sole_polynomial (MultiSet[Value]) MultiSet[MultiSet[Value]] :merge new)`).

## New opportunities the prior note missed

The prior note buried these in Phase-3 or didn't mention them. Each is
materially Phase-1-eligible and adds capability we don't currently have.

### A. Witness reuse via `Map<Expr, Expr>` for canonical-form dedup

**The prior note frames everything around "canonicalize binary Add/Mul
to multiset bag."** But the more leveraged container is `Map`. The
audit's bottleneck — per `equiv_audit.rs:417-434` — is that for each
of N forms in a layer, we run `reduce_kernel(preamble, sexp)` from
scratch (independent EGraph per witness, parallelized by rayon at
`equiv_audit.rs:415-421`). Each saturation rebuilds the same
preamble's analysis relations.

A **single shared EGraph per layer** that interns every witness as a
distinct e-class and runs one global saturation would replay the
analysis pass exactly once. The prior note doesn't consider this. It's
not a container-driven win — it's a structural one — but the container
primitives make it tractable: a `Map<Expr, Expr>` keyed on input
witness fingerprint that records the canonical e-class root after
saturation. The `:merge old` strategy preserves the first-seen root
(deterministic by enumeration order).

Rough sketch: build one `EGraph`, `(let $w_i ...)` for each witness,
saturate once, then for each i extract `$w_i`. Estimated wall-clock
reduction: 5–20× depending on layer size (today the analysis-relation
populate overhead dominates short reductions, see CLAUDE.md
optimization history). **This is Phase-1 eligible** because it doesn't
require rule rewrites — only restructuring `audit_layer_with_mapper`
at `equiv_audit.rs:380-457`. Risk: shared-EGraph extraction order
becomes non-deterministic across layers, but `canonicalize_commutative`
already addresses extraction non-determinism.

### B. `add_primitive` for GPU-level fingerprint identity

The blog post and prior note both treat egglog as a string-in /
string-out reducer. The Rust API is much richer: per the
`InnerProduct` test at `lib.rs:2199-2222`, you can register a
primitive that consumes container values and returns custom types.

Concrete proposal: a `kernel-fingerprint` primitive that, for a given
e-class, computes the GPU kernel's exact 128-bit fingerprint and
unifies e-classes that share it. This **is** the core kernel
canonicalization wrapped as an egglog rule. Today the audit treats
egglog as an oracle that *might* find merges the kernel missed; this
flips the script — egglog gets ground truth from the kernel's own
fingerprint, plus everything else egglog can prove.

Cost: ~80 LOC primitive registration, ~40 LOC bridge to the
existing `crates/gpu-search/src/scheme_a/recheck.rs` `CanonPool`
(per CLAUDE.md memory line "[GPU framework gap closure]"). This is
**Phase 1 material**, not Phase 3.

### C. `Vec<Expr>` for n-ary frontier-construction

The frontier driver at K=17 stores 91M forms; sub-forms in the search
basis are nested Add/Mul chains. Today, every K=17 frontier form
contains a witness bytecode that the audit re-parses to a binary tree
(`witness_to_kernel_sexp_for_basis`). A `Vec<Expr>` container would
let the audit declare `(constructor AddVec ((Vec Expr)) Expr)` and
build flat sequences directly from the witness arena, skipping the
binary-tree parse and the binary-Add canonicalization. The blog
post calls this "flat children list with positional rules"; the
prior note dismisses it as Phase 3 (line 366-368) on the grounds that
positional rules are awkward — but n-ary positional rules **are
exactly what the GPU kernel produces internally**, before the binary
flattening for s-expr emission. We'd be undoing a lossy lowering.

This is Phase 2 eligible (after A or B lands), not Phase 3, because
it directly targets the K≥15 audit-size guard.

### D. Hybrid: replace `BoundedScheduler` with priority-aware scheduler

Today's BoundedScheduler picks the first 100 matches by enumeration
order with no priority (`egglog_runner.rs:18-21`). The
`scheduler::Scheduler` trait's `filter_matches` method receives
`&mut Matches`, which exposes `match_size()` and `get_match(idx)`
(`scheduler.rs:75,85`). A scheduler that prioritizes matches whose
substituted variables are themselves in known-canonical state
(via the analysis relations: `is-Rat`, `finite-kind`, etc.) would
preserve more high-value rule firings within the 100-cap budget.

This is **independent** of containers but unblocked by reading
`scheduler.rs`: ~100 LOC change to swap BoundedScheduler for a
PriorityScheduler. Phase 1 if BoundedScheduler is ever measured to
be hot (currently UNVERIFIED).

### E. `Map<Expr, BigRat>` for arithmetic-fold canonicalization

The prior note files this under "im-pi-coeff via Map<Expr, BigRat>"
in Phase 3 (line 364-366), arguing it requires complex-domain
reasoning. But there's a simpler real-domain use: a normal-form for
`Mul`/`Add` chains as `Map<Expr, BigRat>` (multiplicities → rational
exponents/coefficients) replaces three of today's rules
(`mul_rat_rat`, `add_rat_rat`, `mul_neg_one_bridge`) with one
saturation pass that folds the entire constant subbag in O(n) instead
of pairwise. The audit at K=11 has 30+ Add/Mul chains per witness;
this is a meaningful saving.

The prior note conflates the *use* (im-pi-coeff) with the *primitive*
(Map<K,V>). The primitive is broadly useful; the specific
complex-domain use is just one instantiation. **Phase 2 eligible**.

## Refuted opportunities

### Phase-1 multiset migration as the prior note frames it

The framing in lines 9-24 is overconfident:

> "Adopt egglog `MultiSet<Expr>` for `Add` and `Mul` in the
> generated-kernel audit oracle behind a `--features container-rules`
> Cargo flag, on the EML basis only, in a single experimental landing."

Refutations:

1. **Prior note's "−4 rule count" is the only quantified delta.**
   At 89 rules, that's a 4.5% reduction. The other claimed wins
   ("−40% e-node growth", line 191) extrapolate from the blog's
   2.58M→112k delta on a *Horner-factorization* example, which is
   *not* representative of audit workloads. The audit's e-graph at
   K=11 is dominated by Sub/Recip/Ln/Exp chains (the prior note
   admits this at lines 198-199); only ~15-30% of nodes are
   Add/Mul. Scaling 23× (the blog's ratio) by 0.25 (our share)
   suggests at most 5–6× e-node reduction on the affected
   subset, not "30-50%" overall.
2. **`canonicalize_commutative` rewrite is bigger than +30 LOC.**
   The current parser at `equiv_audit.rs:506-558` is a hand-rolled
   recursive descent over s-expr bytes that special-cases
   `children.len() == 2`. A flat-multiset extraction may produce
   `(multiset-of (multiset-of e1) (multiset-of e2))` literals
   (per `factoring-multisets.egg:75`), which the existing parser
   doesn't recognize. We'd need a separate post-extraction
   normalization pass: parse the multiset literal, extract elements,
   sort lexicographically, re-emit as binary tree to match the
   GPU's witness encoding. Realistic estimate: 100-200 LOC.
3. **Cache invalidation is more painful than acknowledged**
   (line 304-309). `reductions.csv` cache is keyed on
   `rule_hash` (`crates/search/src/kernel_rules.rs:33-43`).
   A migration that adds multiset constructors changes
   `KERNEL_SYNTAX_SOURCE` (line 1183) which is included in
   the conversion fingerprint at `kernel_syntax.rs:935-946`,
   so every existing reduction in `bases/eml/reductions.csv`
   becomes stale. The user is told this in the prior note's
   "Open questions" (line 423-429) but with no estimated
   regenerate-time. The `tree-search generate` cycle for EML
   takes minutes-to-hours per CLAUDE.md "**The `generate`
   command caches results in `reductions.csv`**" section.

### `BoundedScheduler` × rebuilding interaction "needs a 1-day spike"

Lines 254-263. The egglog source (verified: `multiset.rs:11-23`)
shows rebuilding is *element-count* bounded, not rule-match bounded.
The two mechanisms are orthogonal. The "1-day spike" is unnecessary;
20 minutes of source reading would have answered this.

### "Egglog Rust API may not have surfaced MultiSet parsing" (line 296-302)

Refuted via direct file read. Multiset is a `Presort`
(`multiset.rs:42-43`) registered automatically (`lib.rs:370`).
The `(sort MyMS (MultiSet T))` syntax parses out of the box. The
prior note's rejection criterion #3 (line 391-394) is unreachable.

## Adversarial open questions

These are unverifiable from source alone:

1. **What's the actual cost of K=11 audit today?**
   No `cargo bench` baseline exists for `equiv_audit`. The
   `crates/search/benches/search_bench.rs` benches the search
   hot path (matching/non-matching/intern), not the audit path.
   To answer "is BoundedScheduler hot," we'd need a custom bench
   harness invoking `audit_layer_with_basis` at K=11 with
   gungraun or `perf record`. **Recommendation: bench before
   committing to multiset migration.**
2. **Does the K=11 audit currently hit the BoundedScheduler 100
   cap on every reduction, or only on outliers?** The prior note
   claims the cap is being hit (line 152-154) citing the
   `equiv_audit.rs:23-27` docstring, but the docstring is forward-
   looking ("equivalences that require the 101st match silently
   fail to propagate"), not a measured observation. There is no
   code path that logs cap-hit events. **A 1-line change to
   `BoundedScheduler::filter_matches` to record hits would
   eliminate the uncertainty.**
3. **Does the GPU witness encoding round-trip preserve all rule
   coverage that an `AddSet` representation would?** The audit
   converts witness → s-expr → egglog → s-expr → set-equality.
   Whether multiset extraction produces a deterministic order
   that the existing post-parse `canonicalize_commutative` covers
   is unverified — would need an integration test pre-migration
   to check.
4. **What share of K=11 audit egglog wall-clock is rule firing
   vs. extraction vs. typecheck/parse?** Per
   `egglog_runner.rs:78-91`, every reduction calls
   `parse_program` twice + `run_program` twice + `(extract …)`.
   Parse/typecheck of the ~89-rule preamble is paid once per
   reduction. At K=11 with ~5000 forms, that's ~5000×
   89-rule-parse — potentially the dominant cost, in which case
   neither container migration nor scheduler swap helps; what
   helps is the shared-EGraph approach in opportunity A.

## Revised recommendation

The decision-relevant summary:

1. **Don't start with the multiset migration.** The win is real but
   small (5–8% rule count reduction; e-node reduction unverified
   at audit-relevant workloads), the integration cost is larger
   than estimated (multi-arg canonicalization rewrite, cache
   invalidation, witness-bridge n-ary preamble), and the prior
   note's "Phase 1, 1-2 days" estimate is optimistic.

2. **Start with a microbenchmark of the audit path.** Before any
   container work, gate Phase 0 on:
   (a) wall-clock per `reduce_kernel` call on a representative
   K=11 input;
   (b) breakdown of parse / saturate / extract within one
   reduction;
   (c) cap-hit counter integrated into `BoundedScheduler`.

   This is a 1-day task and unlocks all subsequent decisions.

3. **The first leverage win is opportunity A** — shared-EGraph
   audit. Replaces N independent reductions with 1 saturation +
   N extractions. No rule rewriting, no container types, no
   `:merge` strategies; just restructuring
   `audit_layer_with_mapper` at `equiv_audit.rs:380` and removing
   the rayon-per-form parallelism in favor of intra-EGraph
   parallelism (egglog 2.0's database-first backend, per
   CHANGELOG.md "highly parallel new backend"). **Phase 1 effort:
   ~300 LOC.**

4. **Second leverage win is opportunity B** —
   `add_primitive`-registered `kernel-fingerprint` that unifies
   e-classes whose GPU canonical fingerprint matches. This makes
   egglog acknowledge *all* GPU-known merges, then adds
   egglog-only merges on top. Removes the audit's current
   "ground truth" gap. **Phase 2 effort: ~200 LOC.**

5. **Multiset migration becomes Phase 3** — only worthwhile after
   A + B land, and only if the post-bench measurements show
   Add/Mul commutativity rules dominate fire-time. The
   structural argument for `MultiSet<Expr>` is real, but the
   evidence that it's hot is currently absent.

6. **Phase 4 expansions** (in priority order):
   - Opportunity D (priority-aware scheduler) — only if the
     cap-hit counter from step 2 shows >5% cap-hit rate.
   - Opportunity E (`Map<Expr, BigRat>`) for n-ary Rat-fold —
     measured value, not speculative.
   - Opportunity C (`Vec<Expr>` n-ary positional) — only after
     the audit-size guard at K=15 becomes the bottleneck.

7. **CLAUDE.md "Egglog reference" should be marked aspirational.**
   The im-pi-coeff / principal-strip / phased-schedule discussion
   spans 130 lines but describes a system that doesn't ship.
   Either ship the system, or relabel the section "egglog idioms
   we may adopt later." (The prior note recommends this at
   line 358-360 and is correct.)

8. **The 5/10/3 phased-iteration docstring at
   `equiv_audit.rs:28-31` should be deleted or fixed.** It
   describes a schedule that does not exist.

The prior research note's bottom line ("ship multiset migration if
±0 missed-merge-count and <2× wall-clock") is reasonable — but
that decision rule applies to a Phase 3 migration, not a Phase 1
one. The Phase 1 win (and the unblocked-by-no-blocker reality of
upstream container support) sits with the shared-EGraph
restructuring + a `kernel-fingerprint` primitive, neither of which
the prior note considers.

## Verification artifacts

- `crates/dag/src/kernel_syntax.rs:1042` — preamble assembly.
- `crates/dag/src/kernel_syntax.rs:1059-1181` — `KERNEL_RULE_STATIC_TAIL`.
- `crates/dag/src/kernel_syntax.rs:1093-1096` — 4 commutativity rules.
- `crates/dag/src/egglog_runner.rs:8-23` — `BoundedScheduler` (max 100).
- `crates/dag/src/egglog_runner.rs:41` — outer iteration cap (30).
- `crates/dag/src/egglog_runner.rs:69-114` — `reduce_kernel` body.
- `crates/gpu-search/src/equiv_audit.rs:75` — `DEFAULT_AUDIT_SIZE_LIMIT = 10_000`.
- `crates/gpu-search/src/equiv_audit.rs:506-558` — `canonicalize_commutative` (2-arg only).
- `crates/gpu-search/src/equiv_audit.rs:380-457` — `audit_layer_with_mapper`.
- `crates/gpu-search/src/witness.rs:11-44` — witness alphabet (binary by construction).
- `crates/search/src/kernel_rules.rs:31-49` — rule-hash cache key.
- `Cargo.toml:11` — egglog path dep.
- `/home/connorbaker/egglog/Cargo.toml` — workspace v2.0.0.
- `/home/connorbaker/egglog/CHANGELOG.md` — Unreleased + 2.0.0 (2026-02-11).
- `/home/connorbaker/egglog/src/sort/multiset.rs:42-202` — MultiSetSort impl.
- `/home/connorbaker/egglog/src/lib.rs:366-371` — auto-register all containers.
- `/home/connorbaker/egglog/src/lib.rs:2199-2222` — primitive-registration test.
- `/home/connorbaker/egglog/src/scheduler.rs:154,167` — `add_scheduler`,
  `step_rules_with_scheduler`.
- `/home/connorbaker/egglog/tests/factoring-multisets.egg` — full
  multiset-of-multisets worked example.
- `/home/connorbaker/egglog/tests/container-rebuild.egg:1-80` —
  rebuild + push/pop semantics demonstrated.
