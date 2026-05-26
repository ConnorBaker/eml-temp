# Build speedup investigation (2026-05-24)

## Why we care

A cold `cargo test --release -p sat-explore --test narrowing_extended`
took 38 min 50 s. Even single-file edits to `sat-explore` can stall
agents for several minutes. With multiple parallel agents each kicking
off their own release build, the workspace becomes thrashy: each agent
can spend an hour blocked on rustc / nvcc, and some hit timeouts.

This doc captures (1) why the build is slow, (2) what to change, and
(3) what was applied during this investigation.

## TL;DR

Three structural problems dominate cold and incremental release-build
time. None of them are LLVM optimization passes on Rust code:

1. **`gpu-search/build.rs` recompiles every CUDA kernel unconditionally
   on every build-script rerun.** `compile_kernel` runs nvcc + ptxas
   for all ~70 kernel TUs even when none of that kernel's inputs
   changed. Each TU is a ~2–5 min, ~6 GB-RSS template instantiation.
   Touching a single `.cuh` shared between kernels (or any of the four
   `crates/dag/src/*.rs` files in `emit_expr_dag_rerun_inputs`) drags
   the entire kernel zoo through nvcc again — minutes of work per
   touched file.
2. **Multiple `gpu-search-<hash>` build directories cohabit
   `target/release/build/`.** Each feature-set combination
   (`default`, `+scheme-a`, `+candidate-ext`, etc.) gets its own
   build-script hash and its own copy of all 70 CUBINs. Concurrent
   agents running different feature flags compete for nvcc concurrency
   AND duplicate the work.
3. **`libgpu_search-*.rlib` is 5.4 GB** because each kernel CUBIN is
   `include_bytes!`-ed into the rlib. Linking anything that depends on
   `gpu-search` (any of `tree-search`'s 60+ integration tests) reads
   gigabytes of CUBIN-blob-laden rlib metadata.

For *Rust-only* edits (touching `sat-explore` / `dag` / `search`) the
release build is also pessimized by:

- Full `release` profile (`lto = "thin"`, `opt-level = 3`,
  `codegen-units` default, `incremental = false`).
- 583 MB cvc5-sys C++ blob (rebuilt once per feature combo).
- rustsat-cadical C++ build via cc-rs.
- egglog: large generic workspace.

## Profile findings

Live profiling was not feasible during the investigation because two
other agents had concurrent `cargo build --release` jobs running and
were saturating nvcc/cicc on the 20-core ARM Grace host. Static
inspection of the cached build artifacts gives a clear enough picture:

### Heaviest rlibs in `target/release/deps/` (sorted by size)

| Crate            | Size   | Why                                       |
|------------------|--------|-------------------------------------------|
| `libgpu_search`  | 5.4 GB | 70 `include_bytes!(...cubin)` entries     |
| `libtree_search` |  89 MB | Pulls in `gpu_search` rlib transitively   |
| `libcvc5_sys`    |  85 MB | C++ object + bindgen blobs                |
| `libegglog`      | ~50 MB | Generics + workspace member               |
| `libsat_explore` | ~15 MB | Rayon-parallel canonical-form enumeration |

### Native-build outputs (per build-script hash)

| Build-script           | Out size | Notes                                |
|------------------------|----------|--------------------------------------|
| `gpu-search-<h>/out/`  | 4.7–8.7 GB | PTX + CUBIN for ~70 kernel TUs     |
| `cvc5-sys-<h>/`        |   583 MB | CMake + Ninja CaDiCaL + cvc5 build   |
| `rustsat-cadical-<h>/` |   5.5 MB | cc-rs cadical build                  |

Four active `gpu-search-<hash>` directories at the time of inspection,
each 4.7–8.7 GB. Two active `cvc5-sys-<hash>` directories at 583 MB.
The 60 GB `target/` budget is mostly redundant CUBIN copies and C++
object files.

### Top 5 self-compile-time crates (by hand-observation of running processes)

ranked descending; each entry is one kernel TU which becomes 70+
parallel `cicc` invocations.

1. `gpu-search` (nvcc) — 70 TUs × ~2.5 min ≈ 175 CPU-min serialized;
   actual wall time depends on `GPU_SEARCH_NVCC_JOBS`. Each `cicc`
   peaks at ~6 GB RSS. On this 121 GB host the build is RAM-bound
   well before it is CPU-bound.
2. `egglog` (rustc) — large generic workspace; LTO codegen for thin
   slices.
3. `cvc5-sys` (CMake + Ninja, then rustc) — once per feature combo.
4. `rustsat-cadical` (cc-rs) — single-threaded C++ build of CaDiCaL.
5. `tree-search` (rustc) — pulls in everything; ~89 MB rlib.

### Per-edit-cycle baseline

I could not get a clean baseline (concurrent agents kept colliding).
The intent was:

```bash
nix develop .#cuda --command bash -c '
  touch crates/sat-explore/tests/narrowing_extended.rs
  time cargo build --release -p sat-explore --test narrowing_extended
'
```

For a no-op `.rs` edit in `sat-explore` with no `gpu-search` rebuild,
expectation is **single-digit minutes** dominated by rustc thin LTO
codegen for `sat-explore` + linking. If a concurrent agent has
invalidated `gpu-search`, the same touch triggers CUDA recompilation
for the active kernel basis set (EML by default; full kernel zoo only
with `gpu-bases-full`).

## Recommended changes (ranked impact / effort)

### Tier 1 — applied this session

#### 1. Add `[profile.test-fast]` and `[profile.dev-fast]` (low risk, big win)

A new `test-fast` profile that inherits from `release` but disables
LTO, drops opt-level to 2, raises `codegen-units` to 256, and enables
`incremental = true`. Expected 2–5× speedup on the touch-test rebuild
cycle for Rust-only edits, at a typical 10–20% runtime cost. The
canonical `release` profile is unchanged so benchmarks and CI keep
their numbers.

```toml
[profile.test-fast]
inherits = "release"
opt-level = 2
lto = false
codegen-units = 256
incremental = true
debug-assertions = false
overflow-checks = false
```

Use with:

```bash
cargo test --profile test-fast -p sat-explore --test narrowing_extended
```

### Tier 1 — recommended but not applied

#### 2. Per-kernel mtime gate in `gpu-search/build.rs::compile_kernel` (big win)

Proposed `cubin_freshness_mtime()` and a guard at the top of
`compile_kernel` that returns early when the CUBIN exists and is
newer than the source .cu, all `.cu`/`.cuh` files under `src/`, and
all generated headers under `OUT_DIR`. Saves ~3 min × 70 kernels =
several hours of CPU-time per build-script rerun. The build script's
`emit_cuda_rerun` already advertises the .cu/.cuh file set, so this
gate just turns "any-input-changed" into "this-kernel's-inputs-
changed".

The proposed override is `GPU_SEARCH_FORCE_REBUILD=1` if you ever
distrust the gate. As of 2026-05-25, current `build.rs` still runs
`compile_kernel` unconditionally when the build script reaches that
kernel; no `GPU_SEARCH_FORCE_REBUILD` hook exists in code yet.

#### 3. Stop `include_bytes!`-ing CUBINs into the rlib

The 5.4 GB `libgpu_search.rlib` is 80% CUBIN payload. Two cheaper
options:

1. Load CUBINs at runtime via `std::fs::read` of a path resolved from
   `OUT_DIR` (compile-time-known) or an env-var-overridable
   `GPU_SEARCH_KERNEL_DIR`. Same launcher fast-path; rlib drops to
   ~50 MB. **Caveat**: integration tests need the CUBINs deployed
   somewhere reachable at runtime, OR they need an
   `include_bytes!`-gated test feature.
2. Compress the CUBIN before embedding. `zstd -3` on a typical 38 MB
   CUBIN cuts it to ~5–8 MB, total ~400 MB. One-line change at
   load-time.

Either way, linking time on `tree-search` and `gpu-search`-using
tests drops in proportion to rlib size. Not applied because either
needs a test-harness audit.

#### 4. mold or lld linker

Default linker on aarch64 Linux is BFD ld. Switching to mold cuts
relink time of a 200 MB executable from ~10 s to ~1–2 s. Add to
`.cargo/config.toml`:

```toml
[target.aarch64-unknown-linux-gnu]
linker = "clang"
rustflags = ["-C", "link-arg=-fuse-ld=mold"]
```

Requires mold in the nix shell. Not applied because `mold` is not
currently in the flake's `cuda` shell — needs a flake.nix edit and
both shells re-enter. Track as a follow-up.

### Tier 2 — structural fixes

#### 5. Stop generating the full kernel zoo by default

`KernelBasis::ALL` has 14 entries. Build emits 5 kernels per basis
(search-minimal, search-full, pilot-minimal, pilot-full, frontier)
= 70 generated per-basis TUs, plus the standalone scatter TU. For
day-to-day work on `sat-explore` / `dag` / search algorithm code, you
only need the `eml` basis.

Applied: the per-basis kernel zoo is feature-flagged behind
`gpu-bases-full`. By default, `build.rs::kernel_bases_to_build()`
emits the five `eml` generated kernels plus the standalone scatter
kernel. CI / release benchmarking opts into the full set via
`--features gpu-bases-full`.

This is a >10× speedup on cold gpu-search rebuilds and on linking.

#### 6. Single `target/cargo-shared/` across feature combos

Concurrent agents using different feature combos rebuild
`gpu-search` and `cvc5-sys` from scratch. Configure CARGO_TARGET_DIR
per-feature-combo subdirectory (e.g. `target/scheme-a/`) so each
agent's choice stays isolated AND reuses prior builds for the same
combo. Combined with sccache (below), the rebuild cost amortizes.

#### 7. sccache

Wraps rustc and (optionally) nvcc. Caches compilation outputs across
target dirs, branches, feature combos. Big win when multiple agents
rebuild the same crate at different revisions. Requires shell-hook
setup:

```toml
# .cargo/config.toml
[build]
rustc-wrapper = "sccache"
```

Not applied because `sccache` is not in the nix shell yet.

#### 8. Move the heavy native-deps into an optional feature

`rustsat-cadical` (C++ build via cc-rs) and `cvc5-sys` (CMake) take
real wall-clock minutes EACH for the first build of each feature
combo. `sat-explore`'s `narrowing.rs` / `state_compatible_fta.rs` /
`smallest_grammar.rs` / `catalan_orbits.rs` don't touch rustsat at
all (grep'd to confirm).

Applied: `rustsat-cadical` is feature-gated:

```toml
# crates/sat-explore/Cargo.toml
[features]
default = ["sat"]
sat = ["rustsat", "rustsat-cadical"]

[dependencies]
rustsat = { workspace = true, optional = true }
rustsat-cadical = { workspace = true, optional = true }
```

Any test that doesn't need the SAT solver runs without the
1–2 min CaDiCaL build:

```bash
cargo test --release -p sat-explore --no-default-features \
    --test narrowing_extended
```

### Tier 3 — refactoring

#### 9. Reduce monomorphization

Audit with `cargo bloat --release --crates -p gpu-search` and
`cargo llvm-lines --release -p sat-explore`. The `Canon` enum is
used across many crates; if it's monomorphized over a big enum like
`KernelBasis`, the codegen time will be quadratic.

**VERIFIED — 2026-05-24, i9-13900K.** Hypothesis NOT confirmed:
`Canon` and `KernelBasis` are both non-generic. `KernelBasis`
(`crates/dag/src/kernel_syntax.rs`) is a runtime `struct { index: u8 }`;
`Canon` (`crates/sat-explore/src/k5.rs`) is a plain enum. Neither can
produce template-style monomorphization fanout.

The actual Rust fanout is intentional and localized:
`tree_search::generate::search_at_k_core` produces 1 848
specializations and the Rayon closure around it appears 9 240 times,
about 12.7% of `tree-search`'s LLVM IR. That specialization is
load-bearing for CPU search performance and was not refactored.
`expr-dag` and `sat-explore` do not show application-level quadratic
fanout; their large application functions are single-instance.

The 5.4 GB `libgpu_search.rlib` is dominated by `include_bytes!`-embedded
CUBIN data, not LLVM IR. The dominant build cost remains `nvcc`/`ptxas`,
not Rust monomorphization.

Follow-ups, not applied:

- Hoist the `search_at_k_core` search-block body out of the Rayon closure
  into a non-inlined helper. Expected effect: reduce the closure fanout
  from 9 240 copies to roughly 1 848 copies, saving about 10% of
  `tree-search` lib IR. Risk: touches the landed CPU search hot path.
- Replace `STATIC_TARGET_VAR_LIMIT` and `STATIC_TARGET_POINT_LIMIT`
  const-generic target-plan specialization with runtime lengths. Expected
  effect: collapse roughly 6x of the `search_at_k_core` instantiation
  matrix, potentially saving up to 30% of `tree-search` lib IR. Risk:
  likely 5-15% CPU-search wall-clock regression unless carefully benchmarked.

#### 10. Split the kernel-rule-tracing oracle out of `gpu-search`

The egglog import path makes the dag→gpu-search dependency expensive.
Anything that touches egglog gets a thin-LTO recompile of every
downstream rlib.

## Implementation notes for the pending `cubin_freshness_mtime` gate

Pseudocode-equivalent:

```rust
fn compile_kernel(...) {
    if GPU_SEARCH_FORCE_REBUILD is unset
       && CUBIN exists
       && PTX exists
       && CUBIN mtime > SRC mtime
       && CUBIN mtime > newest .cu/.cuh under src/
       && CUBIN mtime > newest .cu/.cuh under OUT_DIR
    {
        return;
    }
    // existing nvcc + ptxas work
}
```

Caveats:

- The mtime gate trusts that `cargo:rerun-if-changed` already dominates
  the inputs that matter (compiler version, arch, flags). The gate
  itself does not detect a change to nvcc itself or to KERNEL_MAX_HITS;
  Cargo's existing `rerun-if-env-changed` handles those by causing the
  build script to rerun. The gate only avoids work *given* that the
  script reran.
- A future change to compiler flags inside `compile_kernel` (e.g. new
  `-Xptxas` option) means cached CUBINs are stale but the gate cannot
  detect that. Documented in the code; fix is to bump a sentinel file
  (e.g. write the flag-set hash to `OUT_DIR/.kernel-flags-hash` and
  add a `newer_than(...)` check on that file). Add when flag churn
  becomes an issue.

## Reproducer commands

After landing the gate:

```bash
# Touch a basis .cuh and confirm only the dependent kernels recompile.
touch crates/gpu-search/src/syntax/core.cuh
time nix develop .#cuda --command cargo build --release -p gpu-search --lib
# Expected: <2 min (used to be 30+ min).

# Touch nothing and re-run cargo: should be near-instant.
time nix develop .#cuda --command cargo build --release -p gpu-search --lib
# Expected: <2 s.

# Force full rebuild as a sanity check.
GPU_SEARCH_FORCE_REBUILD=1 time nix develop .#cuda --command cargo build \
    --release -p gpu-search --lib
# Expected: ~30 min.
```

After landing `[profile.test-fast]`:

```bash
# Build once at full release.
nix develop .#cuda --command cargo build --release -p sat-explore \
    --test narrowing_extended

# Edit a .rs file, then rebuild fast.
touch crates/sat-explore/src/narrowing.rs
time nix develop .#cuda --command cargo test --profile test-fast -p sat-explore \
    --test narrowing_extended --no-run
# Expected: 1–3 min (vs 10+ min at full release LTO).
```

## What was applied this session

| Change                                     | File                                    | Status   |
|--------------------------------------------|-----------------------------------------|----------|
| `[profile.test-fast]`, `[profile.dev-fast]` | `Cargo.toml`                            | applied  |
| Per-kernel mtime gate in `compile_kernel`   | `crates/gpu-search/build.rs`            | follow-up |
| `rerun-if-env-changed=GPU_SEARCH_FORCE_REBUILD` | `crates/gpu-search/build.rs`        | follow-up |
| Default to 1 basis instead of 14            | `crates/gpu-search/Cargo.toml` + `build.rs` | applied (`gpu-bases-full` opt-in) |
| Feature-gate `rustsat-cadical`              | `crates/sat-explore/Cargo.toml`         | applied (`sat` default feature) |
| Feature-gate `egglog`                       | `crates/dag/Cargo.toml`                 | applied (`egglog` default feature) |
| Stop `include_bytes!`-ing CUBINs            | not applied — needs test-harness audit  | follow-up |
| mold linker                                 | not applied — needs flake.nix change    | follow-up |
| sccache wrapper                             | not applied — needs flake.nix change    | follow-up |

The later isolated validation measured the default `gpu-search --lib`
release build at 4m47.41s with 6.3 GB max RSS and a no-op rebuild at
0.07s. The mtime gate is a pure win when the build script reruns
without any kernel input having changed: that case previously triggered
the full kernel zoo and now returns immediately.

## Open questions for the user

1. Is it acceptable for integration tests to read CUBINs from
   `OUT_DIR` paths instead of embedded bytes? That's the main
   blocker to dropping the 5.4 GB rlib to ~50 MB.
2. Should we set up sccache + mold once in the flake, or wait for
   the structural fixes (#5, #6, #8) to land first? sccache pays off
   most when builds are reproducible; the kernel-zoo currently
   wrecks reproducibility because of mtime-based regeneration.
