//! GPU-accelerated search for K-minimal basis trees using CUDA.
//!
//! All machinery is **exact symbolic** — no floating-point reasoning
//! anywhere. The kernel interns canonical forms into a per-thread
//! node pool; two trees are "equal" iff the pool hash matches.
//!
//! # Workloads and kernel TUs
//!
//! This crate implements several CUDA workloads plus one host audit path.
//! Each targets a different question:
//!
//! | Mode         | Question                                            | Launcher             | Kernel image      | Kernel entry points                                                    |
//! |--------------|-----------------------------------------------------|----------------------|-------------------|------------------------------------------------------------------------|
//! | **Search**   | Does any K-tree over the base evaluate to *target*? | `launch_rewrite.rs`  | `kernel_search` / `kernel_tt` | `search_kernel_rewrite_vars{1,2}_batched`, `search_kernel_tt_vars{1,2}_batched` |
//! | **Pilot**    | How many distinct canonical forms |R(K)| exist?     | `launch_pilot.rs`    | `kernel_pilot` / `kernel_tt_pilot` | `pilot_fingerprint_kernel_vars{1,2}_batched`, `pilot_fingerprint_kernel_tt_vars{1,2,3}_batched` |
//! | **Frontier** | Build `R_k` layer-by-layer up to `max_k`.           | `launch_frontier.rs` | `kernel_frontier` / `kernel_tt_frontier` | `frontier_join_kernel_binary`, `frontier_join_kernel_tt_ternary`       |
//! | **Scatter**  | How should frontier fingerprints be radix-partitioned? | `launch_scatter.rs` | `kernel_scatter` | `scatter_kernel_{naive,warp_aggregated,count_only,scatter_offsets}`    |
//! | **Audit**    | Which frontier forms are equivalent under egglog?   | `equiv_audit.rs`     | (none — host)     | (none — host egglog wrapping `frontier`'s `R_k`)                       |
//!
//! Search and pilot both enumerate `shape_count × |leaves|^n` trees from
//! Catalan/Fuss-Catalan-unranked bytecode (`bytecode.rs`); frontier enumerates
//! joins between already-discovered forms; scatter benchmarks
//! radix partitioning for frontier output; audit post-processes frontier
//! layers on the host.
//!
//! ## Why split kernel TUs
//!
//! The original crate had a single `kernel_rewrite.cu`. That TU now
//! splits into separate CUDA translation units so (a) the 2
//! KiB-per-thread `Fp128 h[POOL_SIZE]` array in pilot/frontier doesn't
//! inflate search's register pressure, (b) scatter experiments don't
//! pull in the rewrite runtime, and (c) each runtime mode loads only
//! the CUBIN image it needs. The default CUDA build emits EML search,
//! TT search, EML pilot, TT pilot, EML frontier, TT frontier, and scatter PTX for inspection plus
//! exact-arch CUBIN for runtime; `--features scheme-a` adds the 64-bit
//! frontier variant. See `build.rs` for the compile mapping.
//!
//! # File layout
//!
//! ```text
//! src/
//! ├── lib.rs                         — this overview + the Rust entry points re-exported below
//! ├── bytecode.rs                    — Fuss-Catalan shape unranking → postfix bytecode compiler (CPU)
//! ├── rule_tracing.rs                — CPU parser for `rule fired: <name>` device-printfs
//! │
//! ├── launch_rewrite.rs              — search launcher (CPU)
//! ├── launch_pilot.rs                — pilot launcher (CPU)
//! ├── launch_frontier.rs             — frontier launcher + 128-bit FNV-1a CPU mirror
//! ├── launch_scatter.rs              — radix-partitioning scatter launcher
//! ├── equiv_audit.rs                 — egglog-based equivalence audit over frontier `R_k`
//! ├── candidate_ext/                 — external-sort frontier driver (`candidate-ext`)
//! ├── scheme_a/                      — 64-bit fingerprint frontier support (`scheme-a`)
//! │
//! ├── kernel_search.cu               — search entry points (nvcc translation unit)
//! ├── kernel_tt.cu                   — TT search entry points (nvcc TU)
//! ├── kernel_pilot.cu                — EML pilot entry points (nvcc TU)
//! ├── kernel_tt_pilot.cu             — TT pilot entry points (nvcc TU)
//! ├── kernel_frontier_ep.cu          — EML frontier entry point (nvcc TU)
//! ├── kernel_tt_frontier_ep.cu       — TT frontier entry point (nvcc TU)
//! ├── kernel_scatter_ep.cu           — radix scatter entry points (nvcc TU)
//! ├── kernel_scheme_a.cu             — optional Scheme A frontier entry point
//! ├── kernel_pilot_fingerprint.cuh   — pool_subtree_hash + pilot impl template
//! ├── kernel_frontier.cuh            — frontier impl template
//! ├── rewrite_search_kernel.cuh      — search impl template (shared Basis/Runtime)
//! ├── rewrite_kernel_config.cuh      — POOL_SIZE / MAX_LEAVES / INTERN_CAP
//! ├── flat_pool_machine.cuh          — per-thread State + intern helpers
//! ├── eml_search_basis.cuh           — EML basis metadata, combine, Target dispatch
//! ├── tt_search_basis.cuh            — TT basis metadata, ternary combine, Target dispatch
//! ├── witness.rs                     — concrete frontier witness byte alphabet
//! │
//! ├── rewrite/                       — interpret_runtime, computes, plans, audits
//! ├── theory/{eml,tt}/               — rewrite rules, canonical seeds
//! └── syntax/{eml,tt}/               — Kinds tuple, Expr handles, priority table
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
mod launch_common;
pub mod launch_frontier;
mod launch_pilot;
mod launch_rewrite;
pub mod launch_scatter;
mod module_image;
pub mod rule_tracing;
#[cfg(feature = "scheme-a")]
pub mod scheme_a;
pub mod witness;

/// CUDA kernel entry-point names. One source of truth shared by every
/// launcher (`launch_*.rs`) and every profiler / tester that needs to
/// invoke `ncu --kernel-name` or `load_function` by name.
///
/// If a kernel is renamed in its `.cu` file, update the matching
/// constant here and the compiler will surface every caller — no
/// silent string-literal drift across launchers, profilers, and
/// the `ptx_invariants` test.
pub mod kernels {
    pub const SEARCH_VARS1: &str = "search_kernel_rewrite_vars1_batched";
    pub const SEARCH_VARS2: &str = "search_kernel_rewrite_vars2_batched";
    pub const TT_SEARCH_VARS1: &str = "search_kernel_tt_vars1_batched";
    pub const TT_SEARCH_VARS2: &str = "search_kernel_tt_vars2_batched";
    pub const PILOT_VARS1: &str = "pilot_fingerprint_kernel_vars1_batched";
    pub const PILOT_VARS2: &str = "pilot_fingerprint_kernel_vars2_batched";
    pub const TT_PILOT_VARS1: &str = "pilot_fingerprint_kernel_tt_vars1_batched";
    pub const TT_PILOT_VARS2: &str = "pilot_fingerprint_kernel_tt_vars2_batched";
    pub const TT_PILOT_VARS3: &str = "pilot_fingerprint_kernel_tt_vars3_batched";
    pub const FRONTIER_BINARY: &str = "frontier_join_kernel_binary";
    pub const TT_FRONTIER_TERNARY: &str = "frontier_join_kernel_tt_ternary";
    pub const SCATTER_NAIVE: &str = "scatter_kernel_naive";
    pub const SCATTER_WARP_AGGREGATED: &str = "scatter_kernel_warp_aggregated";
    pub const SCATTER_COUNT_ONLY: &str = "scatter_kernel_count_only";
    pub const SCATTER_SCATTER_OFFSETS: &str = "scatter_kernel_scatter_offsets";
    /// Scheme A 64-bit-fingerprint frontier kernel entry point. Only
    /// present when the `scheme-a` feature is active; the kernel is
    /// compiled from `src/kernel_scheme_a.cu` with `-DSCHEME_A` and
    /// ships alongside the default 128-bit frontier image.
    #[cfg(feature = "scheme-a")]
    pub const FRONTIER_BINARY_SCHEME_A: &str = "frontier_join_kernel_binary_scheme_a";
}

pub mod kernel_manifest {
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub enum AotKernelWorkload {
        Search,
        Pilot,
    }

    impl AotKernelWorkload {
        fn to_launch_workload(self) -> crate::launch_common::KernelWorkload {
            match self {
                Self::Search => crate::launch_common::KernelWorkload::Search,
                Self::Pilot => crate::launch_common::KernelWorkload::Pilot,
            }
        }
    }

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct AotKernelSpecialization {
        pub workload: AotKernelWorkload,
        pub base_name: &'static str,
        pub target_vars: usize,
        pub kernel_name: &'static str,
    }

    pub fn kernel_name(
        workload: AotKernelWorkload,
        base_name: &str,
        target_vars: usize,
    ) -> Option<&'static str> {
        crate::launch_common::kernel_specialization(
            workload.to_launch_workload(),
            base_name,
            target_vars,
        )
        .map(|spec| spec.kernel_name)
    }

    pub fn supported_target_vars(workload: AotKernelWorkload, base_name: &str) -> Vec<usize> {
        crate::launch_common::supported_kernel_target_vars(workload.to_launch_workload(), base_name)
    }

    pub fn all_kernel_specializations() -> Vec<AotKernelSpecialization> {
        crate::launch_common::KERNEL_SPECIALIZATIONS
            .iter()
            .map(|spec| AotKernelSpecialization {
                workload: match spec.workload {
                    crate::launch_common::KernelWorkload::Search => AotKernelWorkload::Search,
                    crate::launch_common::KernelWorkload::Pilot => AotKernelWorkload::Pilot,
                },
                base_name: spec.base_name,
                target_vars: spec.target_vars,
                kernel_name: spec.kernel_name,
            })
            .collect()
    }
}

pub use equiv_audit::{
    AuditConfig, DEFAULT_AUDIT_SIZE_LIMIT, DEFAULT_AUDIT_THREADS, EquivalenceClass, FullAudit,
    LayerAudit, audit_all_layers, audit_all_layers_tt, audit_layer, audit_layer_tt,
    audit_layer_with, audit_layer_with_faithful, audit_layer_with_tt, audit_layer_with_tt_faithful,
    build_eml_kernel_preamble, build_tt_preamble, eml_witness_to_kernel_sexp, sexp_to_witness,
    sexp_to_witness_for_syntax, tt_sexp_to_witness, tt_witness_to_kernel_sexp, tt_witness_to_sexp,
    witness_to_sexp, witness_to_sexp_for_syntax,
};
pub use expr_dag::{Base, ExprDag, Leaf, LeafKind, LeafPolicy, NodeId};
pub use launch_frontier::{
    FrontierSearchResult, FrontierWorkspace, JoinOutputs, default_binary_seeds,
    default_binary_seeds_tt, default_frontier_seeds_for_vars, default_frontier_seeds_tt_for_vars,
    run_frontier_search, run_frontier_search_tt, run_frontier_search_tt_with,
    run_frontier_search_with, target_fingerprint, tt_target_fingerprint,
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
        nullary_fingerprint, rat_fingerprint, rat_fingerprint_with_disc, unary_fp,
    };
}
pub use launch_pilot::{PilotResult, RawPilotResult, gpu_pilot_at_k, gpu_pilot_raw};

/// Run GPU search using structural term rewriting (zero false positives).
pub fn gpu_search_rewrite_at_k(
    k: u32,
    base: &dyn Base,
    target_name: &str,
    target_vars: usize,
    shape_counts: &[u64],
) -> Result<Vec<(String, u32)>, String> {
    launch_rewrite::gpu_search_rewrite_at_k(k, base, target_name, target_vars, shape_counts)
}

pub use launch_rewrite::{
    gpu_search_rewrite_supported_targets, gpu_search_rewrite_supports_target,
    gpu_search_rewrite_supports_target_for_base, gpu_search_rewrite_target_vars,
};
pub use witness::{WitnessAlphabet, WitnessLeaf, WitnessSyntax};

/// Check if a CUDA device is available.
pub fn gpu_available() -> bool {
    cudarc::driver::CudaContext::new(0).is_ok()
}
