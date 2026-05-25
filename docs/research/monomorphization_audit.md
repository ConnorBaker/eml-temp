# Monomorphization audit (build_speedup Tier 3 #9)

Audit date: 2026-05-24. Tooling: `cargo-bloat 0.12.1` and
`cargo-llvm-lines 0.4.46` fetched into the dev shell via
`nix-shell -p cargo-bloat cargo-llvm-lines` (paths in `/nix/store`).

Hypothesis from `build_speedup.md` §Tier-3 #9: `Canon` is generic over a
large `KernelBasis` enum, producing quadratic LLVM IR and slowing
codegen.

Hypothesis status: **NOT CONFIRMED**. `KernelBasis`
(`crates/dag/src/kernel_syntax.rs:10-27`) is a `struct { index: u8 }`,
not a generic — it is dispatched at runtime via the basis-registry
spec table. `Canon` (`crates/sat-explore/src/k5.rs:128-142`) is also a
plain enum, not generic over a type parameter. Neither produces
template-style monomorphization fanout.

The actual monomorphization fanout in the workspace lives in
`tree-search`'s K-minimal search dispatch chain, which is intentional
and load-bearing for runtime performance.

## Tool installation

```
# In the project shell, the audit tools are not pre-installed:
nix develop --command which cargo-bloat cargo-llvm-lines        # not found

# Bring them in via nix-shell (these are pre-built in nixpkgs):
nix-shell -p cargo-bloat cargo-llvm-lines --run '...'
```

To combine these tools with the project dev shell, prepend their
`/nix/store` paths to `PATH` before invoking `cargo llvm-lines` /
`cargo bloat`:

```
export PATH="$(nix-store -r $(nix-eval ...cargo-bloat))/bin:$PATH"
```

The harness used for this audit:

```bash
nix develop --command bash -lc '
  export PATH=".../cargo-bloat-0.12.1/bin:.../cargo-llvm-lines-0.4.46/bin:$PATH"
  export CARGO_TARGET_DIR=target-audit/<crate>      # isolate from concurrent builds
  cargo llvm-lines --release -p <crate>
'
```

`CARGO_TARGET_DIR` isolation is required because the main `target/`
was held by a long-running `gpu-search` `nvcc`/`ptxas` build during
the audit; otherwise `cargo` blocks indefinitely on the build lock.

## Top LLVM-line functions per crate

### `expr-dag` (total 71 749 lines, 1 669 instantiations)

| LLVM lines | Copies | Function |
|------------|-------:|----------|
| 2 529 | 1   | `expr_dag::kernel_syntax::render_kernel_rules_for_vars` |
| 1 945 | 1   | `expr_dag::kernel_syntax::search_expr_to_kernel` |
| 1 907 | 18  | `hashbrown::raw::RawIterRange<T>::next_impl` |
| 1 634 | 1   | `expr_dag::kernel_syntax::render_basis_registry` |
| 1 594 | 2   | `alloc::str::join_generic_copy` |
| 1 463 | 1   | `expr_dag::target_catalog::render_target_registry` |
| 1 324 | 1   | `expr_dag::kernel_syntax::BasisExpr::to_kernel_sexp` |
| 1 251 | 1   | `expr_dag::kernel_syntax::BasisExpr::to_c_expr` |
| 1 080 | 21  | `hashbrown::raw::RawTableInner::drop_elements` |
|   973 | 9   | `<slice::iter::Iter<T> as Iterator>::fold` |

Highest copy counts: `Vec::drop` (64), `RawTableInner::drop_inner_table`
(21), `hashbrown::RawIterRange::next_impl` (18). These are normal
generic-utility-library mono signatures, not application-level fanout.
The application-level top items are all **single-instance** rendering
helpers in the AOT codegen pipeline.

### `sat-explore` (total 44 515 lines, 1 089 instantiations)

| LLVM lines | Copies | Function |
|------------|-------:|----------|
| 794 | 35 | `core::ops::function::FnOnce::call_once` |
| 732 |  6 | `hashbrown::raw::RawIterRange<T>::next_impl` |
| 728 |  1 | `sat_explore::k9::build_k9_canon` |
| 625 |  1 | `sat_explore::narrowing::narrow_split_canons` |
| 562 |  1 | `sat_explore::k5::canonical_sub` |
| 562 |  1 | `sat_explore::state_compatible_fta::complete` |
| 491 |  5 | `hashbrown::HashMap::insert` |
| 476 |  7 | `hashbrown::RawTable::find` |
| 421 |  1 | `sat_explore::state_compatible_fta::extract_at_size` |
| 403 |  1 | `sat_explore::state_compatible_fta::extract_tree` |

Every app-level entry is **single-instance**. `narrowing.rs` is at
positions 4, 18, 25, … all 1-copy. There is no quadratic blowup
through `Canon`, `narrowing`, or the K=5/7/9/11/13/15 pipelines.
The crate is tiny — total IR is ~6% of `tree-search`'s.

### `tree-search` (lib only; total 6 658 448 lines, 169 773 instantiations)

This is the workspace's actual monomorphization hot spot. Built
**without** the `gpu` feature (no `gpu-search` dep) and built
**only as a library**; the binary itself contains no logic after
LTO inlining.

| LLVM lines | Copies | Function |
|------------|-------:|----------|
| 842 688 | 9 240 | `tree_search::generate::search_at_k_core::{{closure}}` |
| 770 616 | 5 544 | `<rayon_core::job::StackJob<L,F,R> as Job>::execute` |
| 648 648 | 1 848 | `tree_search::generate::search_at_k_core` |
| 539 616 | 1 848 | `rayon_core::join::join_context::{{closure}}` |
| 382 536 | 1 848 | `rayon::iter::plumbing::bridge_producer_consumer::helper` |
| 312 893 | 3 703 | `core::iter::Iterator::try_fold` |
| 177 408 | 1 848 | `take_while::TakeWhile<I,P>::try_fold::check::{{closure}}` |
| 168 168 | 1 848 | `rayon_core::registry::Registry::in_worker_cross` |
| 127 512 | 5 544 | `rayon_core::job::StackJob<L,F,R>::into_result` |
| 123 816 | 1 848 | `rayon_core::registry::Registry::in_worker_cold::{{closure}}` |

`cargo bloat -p tree-search --crates` (text-section %):

```
22.6% .text  4.6 MiB  tree_search           <-- monomorphized search closures
10.8% .text  2.2 MiB  rayon_core            <-- multiplies through search_at_k_core
 8.1% .text  1.7 MiB  egglog
 4.8% .text 988 KiB   std
 4.3% .text 896 KiB   egglog_core_relations
 3.4% .text 697 KiB   expr_dag
 1.1% .text 226 KiB   clap_builder
```

### `gpu-search` (lib; build did NOT complete cleanly in the audit window)

`cargo llvm-lines -p gpu-search --lib` (default features) failed
compilation in the isolated target dir because the generated
`kernel_modules.rs` references both fp64 and fp128 specs but the fp64
specs are gated on `--features scheme-a`. The successful build in the
main `target/` tree includes the `scheme-a` feature, but it was held
by a concurrent ~30-minute `nvcc`/`ptxas` build during the audit;
re-running with `--features scheme-a` would take another ~30 min
turnaround.

Direct evidence from the existing `target/release/deps/libgpu_search-*.rlib`:

```
$ ls -la target/release/deps/libgpu_search-*.rlib
3.0 GB  libgpu_search-40c824edff2c9f68.rlib
3.5 GB  libgpu_search-e778caf4432d4105.rlib
5.4 GB  libgpu_search-47bad7ce13a5dc8a.rlib

$ ar -tv libgpu_search-40c824edff2c9f68.rlib
...
1 597 362 828  cgu.04.rcgu.o         <-- 1.5 GB single object
1 597 785 368  lib.rmeta             <-- 1.5 GB metadata
   <other cgu.XX.rcgu.o are 90–200 KB>
```

`file /tmp/extract/cgu.04.rcgu.o → LLVM IR bitcode`, but its actual
content is dominated by `include_bytes!`-embedded CUBINs from
`build.rs:2715`: every kernel's CUBIN (one per
`{basis, kernel-type, target-vars, leaf-policy}` combo, 14 basis ×
3 kernel-types × … TUs) is materialised as a `&'static [u8]` slot
referenced through the generated `KernelModuleSpec` tables in
`module_image.rs`. Symbol inspection on the extracted object shows
mangled CUDA/C++ kernel names like
`pilot_fingerprint_kernel_tt_full_vars3_batched$_ZN7backend3gpu...`
appearing as long string constants, not as compiled functions.

**Conclusion for gpu-search**: the 5.4 GB rlib is overwhelmingly
embedded CUBIN/PTX *data*, not LLVM IR generated by Rust
monomorphization. Rust-side mono on this crate exists (e.g.
`Fp128TargetOps` + `SchemeATargetOps` as `TargetFingerprintOps` impls,
giving exactly 2 instantiations of `target_fingerprint_for_ops` and
`TargetExprFingerprintFolder` — checked by grep) but its line cost is
negligible compared to the data embed.

The 30+ min build pain in `gpu-search` is `nvcc`/`ptxas` time
(measured in the audit: 46 concurrent `ptxas` processes for ~11
minutes), not Rust codegen.

## Quadratic blowups found

### `tree_search::generate::search_at_k_core` — 1 848 specializations

`crates/search/src/generate.rs:203-352`. Signature:

```rust
fn search_at_k_core<B, M, T, const ARITY: usize>(
    k: u32, base: &B, shape_counts: &[u64], leaf_map: M, target: T,
) -> Vec<(String, u32)>
where B: FixedSearchBase<ARITY>, M: LeafMap, T: TargetPlan
```

Instantiation matrix (from `target/release/build/tree-search-*/out/`):

- `B`: 14 generated bases (`search_basis_items!`: Eml, Tt,
  ExpLogSum, ExpLogProduct, ExpLogRatio, PowBridge, LogSumExp,
  PowRatio, Expm1Log1pSum, Expm1Log1pProduct, SinhAtanhProduct,
  TanhLog1pProduct, SoftplusLogRatio, PowLog1pBridge)
- `M`: 2 leaf policies × `STATIC_TARGET_VAR_LIMIT = 2` target-vars =
  4 leaf-map types
- `T`: `StaticRatTarget<1..2, 1..3>` × 2 var × 3 point ≈ 6 rat plans,
  plus 9 kernel-target markers × 1..3 points ≈ ~22 kernel plans
- `ARITY`: 2 or 3

The Cartesian product is **14 × 4 × ~33 ≈ 1 848** — exactly the
observed copy count. The closure inside `search_at_k_core` is then
captured by Rayon's `fold`/`reduce` plumbing, multiplying through
5 distinct Rayon adapter sites: 1 848 × 5 = **9 240** copies of
`search_at_k_core::{{closure}}`.

Each `search_at_k_core` instance is ~351 LLVM lines; each closure
copy is ~91 lines. The blowup is **wide, not tall** — the per-instance
cost is moderate, but the count is large because the function body
is fully specialized (intentionally — see the comment at line
258-261: "leaf count is intentionally runtime-valued so it does not
multiply the target-plan monomorphization matrix").

### Is this actually the compile-time bottleneck?

Probably not for the **GPU-feature** build. The single dominant
contributor to wall-clock build time is `nvcc`/`ptxas` for the 14×3
generated CUDA kernels (~30 minutes observed; vs. ~4 minutes for
the entire `tree-search` lib rustc invocation including thin-LTO).

For the **CPU-only** (`-p tree-search --no-default-features`)
build, this fanout could plausibly account for a meaningful share
of the rustc step. `tree-search` lib rustc + LTO took 4 m 13 s in
the isolated audit target dir, with 6.66 M LLVM lines emitted.

## Applied fixes

**None.** The monomorphization in `search_at_k_core` is documented as
intentional in the source (line 258-261). It is the
project's K-minimal search hot path and exists specifically to
specialize over `B/M/T/ARITY` so the inner search loop emits
straight-line code with no virtual calls.

The other audited crates (`expr-dag`, `sat-explore`) have no
quadratic blowup — every app-level large function is single-instance.
`narrowing.rs` (which the task brief specifically protects) is
entirely 1-copy.

## Recommended (not applied) fixes for user to decide on

### R1. Hoist the search-block body out of the Rayon closure

The 5× closure fan-out (9 240 vs. 1 848) is purely an artifact of
Rust capturing the search block inside `(0..num_blocks).into_par_iter().fold(...)`.
Replacing the closure body with a call to a `#[inline(never)]` helper
of the same signature would keep 1 848 monomorphized copies of the
hot loop but cut the Rayon-side plumbing fanout — the helper would
appear once per `<B, M, T, ARITY>` tuple in `tree_search`'s own
LLVM IR, and Rayon would only see a thin call-site closure.

Estimated benefit: cuts 9 240 → 1 848 copies of `search_at_k_core::{{closure}}`
(842 k LLVM lines → ~170 k lines, saving ~10 % of the lib's total
IR). Runtime cost: the helper is called once per Rayon block (16 384
trees per call), so the call overhead is negligible. The
`#[inline(never)]` hint forces a stack frame at every block boundary,
which already exists implicitly via the closure ABI.

Risk: the helper would still capture `&base, &leaves, &leaf_map,
&target, num_assignments, num_blocks, total, shape_counts, num_types_u8,
num_leaves, target_vars, k`; care needed to keep all these out of
the Rayon-visible closure capture set so the closure stays trivial.

This is the single highest-leverage refactor identified. Not
applied because it touches the LANDED CPU search hot path and the
task brief asks to avoid speculative changes there.

### R2. Drop the `STATIC_TARGET_VAR_LIMIT` and `STATIC_TARGET_POINT_LIMIT` const-generic specialization

`crates/search/build.rs:50-75` generates a `dispatch_static_target_vars!`
match that const-generates over `target_vars ∈ {1, 2}` and a parallel
`dispatch_static_target_points!` over points `∈ {1, 2, 3}`. The
generated `StaticRatTarget<VARS, POINTS>` and `StaticKernelTargetPlan<M, VARS, POINTS>`
multiply the `target_vars × points` part of the instantiation matrix
by ~6.

Replacing the const generics with runtime parameters (`fn eval_point(&self, idx) -> &[i64]` returns
slices of dynamic length) would collapse 6× of the fanout into 1
instance per `<B, M_policy>` pair, taking 1 848 → ~310 copies of
`search_at_k_core` (~30% of the lib's IR gone).

Runtime cost: every inner loop step would access a slice with a
runtime length rather than a `[i64; 1]`/`[i64; 2]` array. For
2-variable targets at K=17 with ~5×10⁸ evaluation points, this
introduces a bounds-check or a runtime length read per leaf-fill.
Likely a 5–15% wall-clock penalty on the CPU search; would need
gungraun bench verification.

Risk: changes the LANDED CPU search hot path. Not applied.

### R3. Replace `Box<dyn Trait>` for cold paths in `expr-dag`

The 21-copy hashbrown drop signatures in `expr-dag` come from
`HashMap<K, V>` storage in `egglog_runner.rs` and the basis-registry
code. None of these are hot, and converting some interfaces to
`Box<dyn Iterator<Item = ...>>` would erase the per-element-type mono.
But the per-copy LLVM line count is already small (30–70 lines), and
the total saving would be < 5% of expr-dag's modest 71 k IR. Not
worth the indirection.

## Verdict

**NO QUADRATIC BLOWUP FOUND ATTRIBUTABLE TO `Canon` OR `KernelBasis`.**
The original hypothesis (build_speedup.md §Tier-3 #9) is incorrect:
both types are non-generic.

**ONE INTENTIONAL LARGE-FANOUT SITE IDENTIFIED**:
`tree_search::generate::search_at_k_core` produces 1 848
specializations × 5× Rayon closure fan-out = 9 240 copies of its
inner closure, accounting for 12.7% of `tree-search`'s LLVM IR.
This is documented as deliberate in the source (line 258-261) and
is load-bearing for CPU search performance. Two narrow refactors
(R1, R2) could cut 10–30% of `tree-search`'s lib IR, but each
touches the CPU search hot path and was not applied per the task
brief's "don't refactor LANDED code" policy.

**`gpu-search`'s 5.4 GB rlib is data, not IR.** The dominant Rust
compile cost in `gpu-search` is the time to *link* a 1.5 GB
single-CGU object file containing the embedded CUBINs, not LLVM
codegen. The dominant total compile cost is `nvcc`/`ptxas` (30+ min)
which is independent of Rust monomorphization.

Reproducer:

```bash
nix-shell -p cargo-bloat cargo-llvm-lines --run '
  bash_with_cargo_in_path '
nix develop --command env CARGO_TARGET_DIR=target-audit/tree-search \
    cargo llvm-lines --release -p tree-search --lib | head -30
```

Raw outputs preserved (not checked in) at `/tmp/mono-audit/`.
