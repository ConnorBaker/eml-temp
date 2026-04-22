//! GPU-accelerated search for K-minimal EML trees using CUDA.
//!
//! All machinery is **exact symbolic** — no floating-point reasoning
//! anywhere. The kernel interns canonical forms into a per-thread
//! node pool; two trees are "equal" iff the pool hash matches.
//!
//! # Four modes, three kernels
//!
//! This crate implements four distinct GPU workloads over a shared
//! rewrite runtime. Each targets a different question:
//!
//! | Mode         | Question                                            | Launcher             | Kernel PTX        | Kernel entry points                                                    |
//! |--------------|-----------------------------------------------------|----------------------|-------------------|------------------------------------------------------------------------|
//! | **Search**   | Does any K-tree over the base evaluate to *target*? | `launch_rewrite.rs`  | `kernel_search`   | `search_kernel_rewrite_{unary,binary}_batched`                         |
//! | **Pilot**    | How many distinct canonical forms |R(K)| exist?     | `launch_pilot.rs`    | `kernel_pilot`    | `pilot_fingerprint_kernel_{unary,binary}_batched`                      |
//! | **Frontier** | Build `R_k` layer-by-layer up to `max_k`.           | `launch_frontier.rs` | `kernel_frontier` | `frontier_join_kernel_binary`                                          |
//! | **Audit**    | Which frontier forms are equivalent under egglog?   | `equiv_audit.rs`     | (none — host)     | (none — host egglog wrapping `frontier`'s `R_k`)                       |
//!
//! Search and pilot both enumerate `C_n × |leaves|^n` trees from a
//! Catalan-unranked bytecode (`bytecode.rs`); frontier enumerates
//! pair-joins between already-discovered forms; audit post-processes
//! frontier output.
//!
//! ## Why three kernels instead of one
//!
//! The original crate had a single `kernel_rewrite.cu`. That TU now
//! splits into three so (a) the 2 KiB-per-thread `Fp128 h[POOL_SIZE]`
//! array in pilot/frontier doesn't inflate search's register
//! pressure, and (b) each kernel's cold JIT cost is paid only when
//! that kernel runs. See `build.rs` for the compile mapping.
//!
//! # File layout
//!
//! ```text
//! src/
//! ├── lib.rs                         — this overview + the Rust entry points re-exported below
//! ├── bytecode.rs                    — Catalan shape → postfix bytecode compiler (CPU)
//! ├── rule_tracing.rs                — CPU parser for `rule fired: <name>` device-printfs
//! │
//! ├── launch_rewrite.rs              — search launcher (CPU)
//! ├── launch_pilot.rs                — pilot launcher (CPU)
//! ├── launch_frontier.rs             — frontier launcher + 128-bit FNV-1a CPU mirror
//! ├── equiv_audit.rs                 — egglog-based equivalence audit over frontier `R_k`
//! │
//! ├── kernel_search.cu               — search entry points (nvcc translation unit)
//! ├── kernel_pilot.cu                — pilot entry points (nvcc TU)
//! ├── kernel_frontier_ep.cu          — frontier entry point (nvcc TU)
//! │
//! ├── kernel_pilot_fingerprint.cuh   — pool_subtree_hash + pilot impl template
//! ├── kernel_frontier.cuh            — frontier impl template
//! ├── rewrite_search_kernel.cuh      — search impl template (shared Basis/Runtime)
//! ├── rewrite_kernel_config.cuh      — POOL_SIZE / MAX_LEAVES / INTERN_CAP
//! ├── flat_pool_machine.cuh          — per-thread State + intern helpers
//! ├── eml_search_basis.cuh           — Leaf alphabet, combine, Target dispatch
//! │
//! ├── rewrite/                       — interpret_runtime, computes, plans, audits
//! ├── theory/eml/                    — rewrite rules, canonical seeds
//! └── syntax/eml/                    — Kinds tuple, Expr handles, priority table
//! ```
//!
//! # Fingerprints
//!
//! Pilot and frontier both hash the per-thread pool into a 128-bit
//! dual-channel FNV-1a (two independent 64-bit channels,
//! constants in `fingerprint` below). The CPU side mirrors the
//! algorithm for target lookup and kernel-cross-check. Commutative
//! operators (Add, Mul) sort children by hash before folding, so
//! intern-order divergence between threads can't leak into the
//! fingerprint. See `kernel_pilot_fingerprint.cuh::pool_subtree_hash`
//! and `launch_frontier::binary_fp`.
//!
//! # Module visibility
//!
//! * `launch_frontier`, `bytecode`, `equiv_audit`, `rule_tracing`,
//!   `fingerprint` — `pub`; downstream binaries and tests reach in.
//! * `launch_pilot`, `launch_rewrite` — private; only the re-exported
//!   entry points (`gpu_pilot_at_k`, `gpu_search_rewrite_at_k`, …) are
//!   part of the public surface.
//!
//! # Testing conventions
//!
//! Tests that need a real CUDA device
//! (`tests/kernel_hash_crosscheck.rs`) probe `CudaContext::new(0)`
//! at runtime and skip cleanly with a stderr note when no GPU is
//! present; CUDA-less CI reports a pass. Tests that invoke egglog
//! (`equiv_audit::tests::reduce_*`) are `#[ignore]`d because each
//! saturation takes seconds — run with `cargo test -p gpu-search --lib
//! -- --ignored` to include them. The full rule-tracing e2e test
//! (`tests/rule_tracing_e2e.rs`) rebuilds `tree-search` with
//! `--features rule-tracing` into `target/rule-tracing-e2e/`; also
//! `#[ignore]`d. Unit tests that don't need GPU or egglog run via
//! `cargo test -p gpu-search --lib` with no flags.

pub mod bytecode;
#[cfg(feature = "candidate-ext")]
pub mod candidate_ext;
pub mod equiv_audit;
pub mod launch_frontier;
mod launch_pilot;
mod launch_rewrite;
pub mod launch_scatter;
pub mod rule_tracing;
#[cfg(feature = "scheme-a")]
pub mod scheme_a;

/// PTX kernel entry-point names. One source of truth shared by
/// every launcher (`launch_*.rs`) and every profiler / tester that
/// needs to invoke `ncu --kernel-name` or `load_function` by name.
///
/// If a kernel is renamed in its `.cu` file, update the matching
/// constant here and the compiler will surface every caller — no
/// silent string-literal drift across the two Rust launchers + the
/// `bench` subcommand + the `ptx_invariants` test.
pub mod kernels {
    pub const SEARCH_UNARY: &str = "search_kernel_rewrite_unary_batched";
    pub const SEARCH_BINARY: &str = "search_kernel_rewrite_binary_batched";
    pub const PILOT_UNARY: &str = "pilot_fingerprint_kernel_unary_batched";
    pub const PILOT_BINARY: &str = "pilot_fingerprint_kernel_binary_batched";
    pub const FRONTIER_BINARY: &str = "frontier_join_kernel_binary";
    /// Scheme A 64-bit-fingerprint frontier kernel entry point. Only
    /// present when the `scheme-a` feature is active; the kernel is
    /// compiled from `src/kernel_scheme_a.cu` with `-DSCHEME_A` and
    /// ships alongside the default 128-bit frontier PTX.
    #[cfg(feature = "scheme-a")]
    pub const FRONTIER_BINARY_SCHEME_A: &str = "frontier_join_kernel_binary_scheme_a";
}

pub use equiv_audit::{
    AuditConfig, DEFAULT_AUDIT_SIZE_LIMIT, DEFAULT_AUDIT_THREADS, EquivalenceClass, FullAudit,
    LayerAudit, audit_all_layers, audit_layer, audit_layer_with, build_eml_preamble,
    sexp_to_witness, witness_to_sexp,
};
pub use expr_dag::{Base, ExprDag, Leaf, NodeId};
pub use launch_frontier::{
    FrontierSearchResult, FrontierWorkspace, JoinOutputs, default_binary_seeds,
    run_frontier_search, run_frontier_search_with, target_fingerprint,
};
/// Fingerprint helpers — the CPU half of a contract the GPU kernel
/// implements in `kernel_pilot_fingerprint.cuh::pool_subtree_hash`.
/// Both sides must agree bit-for-bit on constants, arity dispatch,
/// and the commutative child-sort; the kernel-cross-check integration
/// test reaches in via this module to keep a single source of truth.
///
/// External callers that just want a target fingerprint to search
/// for should use [`target_fingerprint`] rather than composing these
/// primitives manually.
pub mod fingerprint {
    pub use crate::launch_frontier::{
        binary_fp, fnv1a_hi_init, fnv1a_hi_step, fnv1a_lo_init, fnv1a_lo_step, fp128,
        nullary_fingerprint, rat_fingerprint, unary_fp,
    };
}
pub use launch_pilot::{PilotResult, RawPilotResult, gpu_pilot_at_k, gpu_pilot_raw};

/// Run GPU search using structural term rewriting (zero false positives).
///
/// Supports targets: exp, ln, neg, recip, sub, add, mul, div, sqr.
pub fn gpu_search_rewrite_at_k(
    k: u32,
    base: &dyn Base,
    target_name: &str,
    is_binary: bool,
    catalan: &[u64],
) -> Result<Vec<(String, u32)>, String> {
    launch_rewrite::gpu_search_rewrite_at_k(k, base, target_name, is_binary, catalan)
}

/// Check if a CUDA device is available.
pub fn gpu_available() -> bool {
    cudarc::driver::CudaContext::new(0).is_ok()
}

/// Format a tree as an S-expression.
/// Used by launch_rewrite.rs for formatting GPU hits.
fn format_tree_sexp_for_verify(
    base: &dyn Base,
    leaves: &[Leaf],
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    catalan: &[u64],
) -> String {
    if num_leaves == 1 {
        let t = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return leaves[t].sexp.to_string();
    }
    let n = num_leaves as usize;
    let mut remaining = shape_rank;
    let mut left_leaves = 1usize;
    let tag = base.sexp_tag();
    loop {
        let block = catalan[left_leaves - 1].saturating_mul(catalan[n - 1 - left_leaves]);
        if remaining < block {
            let left_rank = remaining / catalan[n - 1 - left_leaves];
            let right_rank = remaining % catalan[n - 1 - left_leaves];
            let left = format_tree_sexp_for_verify(
                base,
                leaves,
                left_leaves as u32,
                left_rank,
                leaf_code,
                leaf_offset,
                catalan,
            );
            let right = format_tree_sexp_for_verify(
                base,
                leaves,
                (n - left_leaves) as u32,
                right_rank,
                leaf_code,
                leaf_offset,
                catalan,
            );
            return format!("({tag} {left} {right})");
        }
        remaining -= block;
        left_leaves += 1;
    }
}
