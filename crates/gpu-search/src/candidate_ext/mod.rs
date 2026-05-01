//! Candidate-Ext — Graefe-style external-merge-sort frontier driver.
//!
//! Full design spec: `docs/research/streaming_frontier.md` §Candidate E
//! (lines 692-731). This module is one half of experiment E6 in
//! `docs/research/radix_partitioning.md` §10 (lines 2379-2413) — the
//! other half being the in-memory Candidate A partitioned-scatter
//! pipeline in `launch_scatter.rs`. E6 runs both drivers side-by-side
//! at K=17 and picks the one that wins on the wall-clock × line-count
//! product:
//!
//! > If Candidate-Ext is within 2× of A's wall-clock at K=17 AND has
//! > ≤50% of A's line-count, **prefer Candidate-Ext**.
//!
//! # Per-layer architecture
//!
//! 1. The host spawns the basis-appropriate frontier join kernel
//!    exactly as the in-memory driver does (`run_frontier_search_with`
//!    / `run_frontier_search_tt_with` in `launch_frontier.rs`). The
//!    kernels are not modified; they still emit `(fp_lo, fp_hi, valid,
//!    form_class)` buffers per decomposition.
//! 2. For every decomposition's kernel output, the host drains the
//!    candidate stream into a flat sorted-array "B-tree"
//!    ([`btree::EarlyAggBtree`]) that collapses duplicates at insert
//!    time (Graefe's early aggregation). If the tree's RAM footprint
//!    exceeds [`spill::DEFAULT_BTREE_BUDGET_BYTES`] the tree sorts +
//!    dedup's itself and spills to a disk run file via
//!    [`spill::SpillRun`].
//! 3. When the layer's kernel runs are all done, an N-way merge
//!    ([`merge::kway_merge`]) consumes the on-disk runs + the in-RAM
//!    hot residue in fp-sorted order.
//! 4. The merged stream is compared against the persistent
//!    `all_fps_sorted.run` registry ([`registry::FpRegistry`]); novel
//!    fps are emitted to this layer's output and merged into the
//!    registry in a single streaming pass.
//! 5. The layer's witness arena is built from the retained
//!    `(d_idx, pair_idx)` tuples, matching the in-memory driver's
//!    [`crate::launch_frontier::FrontierLevel`] byte-for-byte.
//!
//! # Feature gating
//!
//! Everything is behind `#[cfg(feature = "candidate-ext")]`. With the
//! feature disabled the crate compiles the standard 128-bit driver
//! only; no disk I/O code is linked in.

#![cfg(feature = "candidate-ext")]

pub mod btree;
pub mod driver;
pub mod merge;
pub mod registry;
pub mod spill;

pub use btree::{DISK_ENTRY_BYTES, EarlyAggBtree, Entry};
pub use driver::{
    CandidateExtConfig, CandidateExtResult, CandidateExtWorkspace, LayerExtTiming,
    run_candidate_ext_search, run_candidate_ext_search_for_basis,
    run_candidate_ext_search_for_basis_with, run_candidate_ext_search_tt,
    run_candidate_ext_search_tt_with, run_candidate_ext_search_with,
};
pub use merge::kway_merge;
pub use registry::FpRegistry;
pub use spill::{DEFAULT_BTREE_BUDGET_BYTES, SPILL_MAGIC, SpillRun};
