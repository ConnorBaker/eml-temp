//! Candidate-Ext frontier driver.
//!
//! Per-layer analog of [`crate::launch_frontier::run_frontier_search_with`]
//! that substitutes the external-merge-sort pipeline for the
//! in-memory sort+dedup. The GPU kernel launch and output format are
//! unchanged; only the host-side dedup/merge/registry steps differ.
//!
//! # Byte-for-byte contract
//!
//! At matching K the driver's produced
//! [`crate::launch_frontier::FrontierLevel`] (arena, fps,
//! form_classes) MUST be byte-identical to the in-memory driver's
//! output for the same seed + target. The `candidate_ext_set_identity`
//! test at K=7 is the gate; the main agent's K=17 run repeats the
//! check at scale.
//!
//! # Workspace lifetime
//!
//! The [`CandidateExtWorkspace`] owns a scratch directory (under
//! `std::env::temp_dir()`) for spill files + the registry + per-layer
//! novel files. On drop, the entire directory is removed recursively.
//! The driver never writes outside this directory.

#![cfg(feature = "candidate-ext")]

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use rayon::prelude::*;

use crate::launch_frontier::{
    FORM_CLASS_NAMES, FrontierIndex, FrontierLevel, LayerTiming, NUM_FORM_CLASSES, OP_EML_WITNESS,
};

use super::btree::{EarlyAggBtree, Entry};
use super::merge::kway_merge;
use super::registry::{FpRegistry, read_novel_file};
use super::spill::{DEFAULT_BTREE_BUDGET_BYTES, SpillRun, spill_file_path};

/// Tunables for the Candidate-Ext driver. Defaults pick values that
/// match `docs/research/streaming_frontier.md` §Candidate E's
/// reference design.
#[derive(Clone, Debug)]
pub struct CandidateExtConfig {
    /// In-memory B-tree budget in bytes before spilling. Default 8 GB.
    pub btree_budget_bytes: usize,
    /// Optional user-provided scratch directory. If None the driver
    /// creates `$TMPDIR/cand_ext_<pid>_<ns>/` and cleans it up on
    /// drop.
    pub scratch_dir: Option<PathBuf>,
    /// When true (default), the driver keeps all layers' witness
    /// arenas in memory in the returned `FrontierIndex`, matching
    /// the in-memory driver's contract. When false (future work)
    /// arenas could be streamed to disk — not implemented yet.
    pub keep_witnesses_in_memory: bool,
    /// When true (default false), `eprintln!` per-layer timing. Off
    /// by default because the main agent's benchmark harness wraps
    /// the driver and formats its own output.
    pub verbose: bool,
}

impl Default for CandidateExtConfig {
    fn default() -> Self {
        Self {
            btree_budget_bytes: DEFAULT_BTREE_BUDGET_BYTES,
            scratch_dir: None,
            keep_witnesses_in_memory: true,
            verbose: false,
        }
    }
}

/// Per-layer timing breakdown specific to Candidate-Ext. Mirrors
/// [`LayerTiming`] but adds the external-sort-specific time buckets.
#[derive(Clone, Debug, Default)]
pub struct LayerExtTiming {
    pub k: u32,
    pub pairs: u64,
    pub kernel_ms: u64,
    pub btree_insert_ms: u64,
    pub spill_ms: u64,
    pub merge_ms: u64,
    pub registry_merge_ms: u64,
    pub arena_ms: u64,
    pub new_forms: u32,
    pub spill_count: u32,
    /// Total bytes spilled across this layer's spill events. Divide
    /// by 1<<30 for GB.
    pub spill_bytes: u64,
    pub form_class_histogram: [u64; NUM_FORM_CLASSES],
}

impl LayerExtTiming {
    /// Project to a [`LayerTiming`] for backwards-compat consumers.
    /// The external-sort-specific times (btree, spill, merge,
    /// registry_merge) are summed into the `dedup_ms` field so
    /// aggregate numbers are comparable between drivers.
    pub fn as_layer_timing(&self) -> LayerTiming {
        LayerTiming {
            k: self.k,
            pairs: self.pairs,
            kernel_ms: self.kernel_ms,
            dedup_ms: self.btree_insert_ms + self.spill_ms + self.merge_ms,
            arena_ms: self.arena_ms,
            merge_ms: self.registry_merge_ms,
            new_forms: self.new_forms,
            form_class_histogram: self.form_class_histogram,
        }
    }
}

/// Workspace for the Candidate-Ext driver — owns the scratch dir and
/// (optionally) device buffer handles across repeated calls.
pub struct CandidateExtWorkspace {
    /// Absolute path to the scratch dir. Either user-provided (via
    /// `CandidateExtConfig::scratch_dir`) or auto-created under
    /// `std::env::temp_dir()`.
    scratch_dir: PathBuf,
    /// If true the dir was auto-created and should be removed on
    /// drop. User-provided dirs are left alone.
    owns_scratch: bool,
    /// Reusable device-output buffer pool (same contract as the
    /// in-memory driver's `JoinOutputs`).
    outputs: JoinOutputsExt,
    /// Filter-enabled flag, matches `FrontierWorkspace::filter_enabled`.
    pub filter_enabled: bool,
}

impl CandidateExtWorkspace {
    pub fn new(config: &CandidateExtConfig) -> io::Result<Self> {
        let (dir, owns) = if let Some(d) = &config.scratch_dir {
            std::fs::create_dir_all(d)?;
            (d.clone(), false)
        } else {
            let mut p = std::env::temp_dir();
            p.push(format!(
                "cand_ext_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&p)?;
            (p, true)
        };
        Ok(Self {
            scratch_dir: dir,
            owns_scratch: owns,
            outputs: JoinOutputsExt::new(),
            filter_enabled: true,
        })
    }

    pub fn scratch_dir(&self) -> &Path {
        &self.scratch_dir
    }
}

impl Drop for CandidateExtWorkspace {
    fn drop(&mut self) {
        if self.owns_scratch {
            // Best-effort cleanup — a failed rmdir means the user
            // will find leftover files in $TMPDIR but is otherwise
            // harmless. Don't panic from a Drop.
            let _ = std::fs::remove_dir_all(&self.scratch_dir);
        }
    }
}

/// Same device-output layout as [`crate::launch_frontier::JoinOutputs`]
/// (4 parallel buffers: fp_lo, fp_hi, valid, form_class). Kept as a
/// private type inside the candidate_ext module so the driver can
/// reuse buffers across decompositions without exposing them to
/// unrelated launchers. Name differs to avoid symbol-clash with the
/// in-memory driver.
struct JoinOutputsExt {
    fp_lo: Option<CudaSlice<u64>>,
    fp_hi: Option<CudaSlice<u64>>,
    valid: Option<CudaSlice<u8>>,
    form_class: Option<CudaSlice<u8>>,
    capacity: usize,
}

impl JoinOutputsExt {
    fn new() -> Self {
        Self {
            fp_lo: None,
            fp_hi: None,
            valid: None,
            form_class: None,
            capacity: 0,
        }
    }

    fn ensure_capacity(
        &mut self,
        stream: &Arc<cudarc::driver::CudaStream>,
        needed: usize,
    ) -> Result<(), String> {
        if self.capacity >= needed && self.fp_lo.is_some() {
            return Ok(());
        }
        let new_fp_lo = stream
            .alloc_zeros::<u64>(needed)
            .map_err(|e| format!("JoinOutputsExt fp_lo alloc: {e}"))?;
        let new_fp_hi = stream
            .alloc_zeros::<u64>(needed)
            .map_err(|e| format!("JoinOutputsExt fp_hi alloc: {e}"))?;
        let new_valid = stream
            .alloc_zeros::<u8>(needed)
            .map_err(|e| format!("JoinOutputsExt valid alloc: {e}"))?;
        let new_form_class = stream
            .alloc_zeros::<u8>(needed)
            .map_err(|e| format!("JoinOutputsExt form_class alloc: {e}"))?;
        self.fp_lo = Some(new_fp_lo);
        self.fp_hi = Some(new_fp_hi);
        self.valid = Some(new_valid);
        self.form_class = Some(new_form_class);
        self.capacity = needed;
        Ok(())
    }
}

/// Kernel launch — same contract as [`crate::launch_frontier::launch_frontier_join`]
/// but module-private so Candidate-Ext's flavor of the output-buffer
/// pool is used.
fn launch_frontier_join_ext(
    ctx: &Arc<CudaContext>,
    func: &CudaFunction,
    outputs: &mut JoinOutputsExt,
    witnesses_a: &[u8],
    witness_len_a: u32,
    num_a_full: u64,
    witnesses_b: &[u8],
    witness_len_b: u32,
    num_b_full: u64,
) -> Result<(Vec<u64>, Vec<u64>, Vec<u8>, Vec<u8>, u32), String> {
    if num_a_full > u32::MAX as u64 {
        return Err(format!(
            "launch_frontier_join_ext: num_a={num_a_full} exceeds u32::MAX"
        ));
    }
    if num_b_full > u32::MAX as u64 {
        return Err(format!(
            "launch_frontier_join_ext: num_b={num_b_full} exceeds u32::MAX"
        ));
    }
    let num_a = num_a_full as u32;
    let num_b = num_b_full as u32;
    let stream = ctx.default_stream();
    let total = num_a as u64 * num_b as u64;
    if total == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0));
    }

    let same_buffer = std::ptr::eq(witnesses_a.as_ptr(), witnesses_b.as_ptr())
        && witnesses_a.len() == witnesses_b.len()
        && witness_len_a == witness_len_b;
    let d_witnesses_a = stream
        .memcpy_stod(witnesses_a)
        .map_err(|e| format!("witnesses_a upload: {e}"))?;
    let d_witnesses_b_owned: Option<CudaSlice<u8>> = if same_buffer {
        None
    } else {
        Some(
            stream
                .memcpy_stod(witnesses_b)
                .map_err(|e| format!("witnesses_b upload: {e}"))?,
        )
    };
    let d_witnesses_b_ref: &CudaSlice<u8> = if let Some(ref b) = d_witnesses_b_owned {
        b
    } else {
        &d_witnesses_a
    };

    outputs
        .ensure_capacity(&stream, total as usize)
        .map_err(|e| format!("ensure_capacity: {e}"))?;
    let d_fp_lo = outputs
        .fp_lo
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let d_fp_hi = outputs
        .fp_hi
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let d_valid = outputs
        .valid
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let d_form_class = outputs
        .form_class
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let mut d_overflow: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("overflow counter alloc: {e}"))?;

    let block_size = 256u32;
    let grid = (total + block_size as u64 - 1) / block_size as u64;
    if grid > u32::MAX as u64 {
        return Err(format!("grid {grid} > u32::MAX"));
    }
    let cfg = LaunchConfig {
        grid_dim: (grid as u32, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    unsafe {
        stream
            .launch_builder(func)
            .arg(&d_witnesses_a)
            .arg(&witness_len_a)
            .arg(&num_a)
            .arg(d_witnesses_b_ref)
            .arg(&witness_len_b)
            .arg(&num_b)
            .arg(&mut *d_fp_lo)
            .arg(&mut *d_fp_hi)
            .arg(&mut *d_valid)
            .arg(&mut *d_form_class)
            .arg(&mut d_overflow)
            .launch(cfg)
            .map_err(|e| format!("frontier_join_ext launch: {e}"))?;
    }

    let total_usize = total as usize;
    let fp_lo_view = d_fp_lo.slice(..total_usize);
    let fp_hi_view = d_fp_hi.slice(..total_usize);
    let valid_view = d_valid.slice(..total_usize);
    let form_class_view = d_form_class.slice(..total_usize);
    let fp_lo = stream
        .memcpy_dtov(&fp_lo_view)
        .map_err(|e| format!("fp_lo D→H: {e}"))?;
    let fp_hi = stream
        .memcpy_dtov(&fp_hi_view)
        .map_err(|e| format!("fp_hi D→H: {e}"))?;
    let valid = stream
        .memcpy_dtov(&valid_view)
        .map_err(|e| format!("valid D→H: {e}"))?;
    let form_class = stream
        .memcpy_dtov(&form_class_view)
        .map_err(|e| format!("form_class D→H: {e}"))?;
    let overflow = stream
        .memcpy_dtov(&d_overflow)
        .map_err(|e| format!("overflow D→H: {e}"))?;
    Ok((fp_lo, fp_hi, valid, form_class, overflow[0]))
}

/// Full result of a Candidate-Ext frontier run. Mirrors
/// [`crate::launch_frontier::FrontierSearchResult`] with the
/// additional per-layer external-sort timings + aggregate spill
/// statistics.
pub struct CandidateExtResult {
    pub per_level_sizes: Vec<(u32, u32)>,
    pub per_layer_timing: Vec<LayerExtTiming>,
    pub target_k: Option<u32>,
    pub target_witness: Option<Vec<u8>>,
    pub total_pairs: u64,
    pub total_overflow: u64,
    pub total_spills: u32,
    pub total_spill_bytes: u64,
    pub index: FrontierIndex,
}

/// Fresh-workspace entry point. See [`run_candidate_ext_search_with`].
pub fn run_candidate_ext_search(
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
    config: CandidateExtConfig,
) -> Result<CandidateExtResult, String> {
    let mut workspace = CandidateExtWorkspace::new(&config)
        .map_err(|e| format!("Candidate-Ext workspace init: {e}"))?;
    run_candidate_ext_search_with(
        seed_leaves,
        target_fingerprint,
        max_k,
        &config,
        &mut workspace,
    )
}

/// Drive the frontier DP up to `max_k` via the Graefe external-sort
/// pipeline.
pub fn run_candidate_ext_search_with(
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
    config: &CandidateExtConfig,
    workspace: &mut CandidateExtWorkspace,
) -> Result<CandidateExtResult, String> {
    if max_k < 3 || max_k % 2 != 1 {
        return Err(format!("max_k must be odd and ≥ 3, got {max_k}"));
    }
    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;

    unsafe {
        use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
        let result = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1536);
        if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(format!("set stack size failed: {result:?}"));
        }
    }

    // PTX — reuse the standard frontier kernel; Candidate-Ext is a
    // pure host-side refactor.
    let ptx = if let Ok(path) = std::env::var("KERNEL_PTX_FRONTIER") {
        let src =
            std::fs::read_to_string(&path).map_err(|e| format!("KERNEL_PTX_FRONTIER read: {e}"))?;
        Ptx::from_src(src)
    } else {
        Ptx::from_src(include_str!(concat!(
            env!("OUT_DIR"),
            "/kernel_frontier.ptx"
        )))
    };
    let module = ctx.load_module(ptx).map_err(|e| format!("PTX load: {e}"))?;
    let func = module
        .load_function(crate::kernels::FRONTIER_BINARY)
        .map_err(|e| format!("{} not found: {e}", crate::kernels::FRONTIER_BINARY))?;

    // Initialise the in-memory FrontierIndex AND the on-disk
    // registry. The in-memory index is still the authoritative
    // source for witness arenas — Candidate-Ext streams through
    // disk only for fps.
    let mut index = FrontierIndex::default();
    index.seed_from_leaves(seed_leaves);

    let registry_path = workspace.scratch_dir().join("all_fps_sorted.run");
    let mut registry = FpRegistry::open(&registry_path, workspace.scratch_dir())
        .map_err(|e| format!("registry init: {e}"))?;
    // Seed the registry with the leaf layer's fps (already sorted by
    // index.seed_from_leaves's invariant).
    registry
        .write_initial(&index.all_fps)
        .map_err(|e| format!("registry seed write: {e}"))?;

    let mut per_level_sizes = vec![(1, seed_leaves.len() as u32)];
    let mut per_layer_timing = Vec::new();
    let mut target_k = None;
    let mut target_witness: Option<Vec<u8>> = None;
    let mut total_pairs = 0u64;
    let mut total_overflow = 0u64;
    let mut total_spills = 0u32;
    let mut total_spill_bytes = 0u64;

    // Seed target_k if already in the initial registry.
    if let Some(fp) = target_fingerprint {
        if index.all_fps.binary_search(&fp).is_ok() {
            target_k = Some(1);
            for (leaf, leaf_fp) in seed_leaves {
                if *leaf_fp == fp {
                    target_witness = Some(vec![*leaf]);
                    break;
                }
            }
        }
    }

    for k in (3..=max_k).step_by(2) {
        let layer_start = Instant::now();
        // Capture the scratch-dir path first — we can't hold an
        // immutable borrow on `workspace` while `workspace.outputs`
        // is mutably borrowed by the same call.
        let scratch_dir = workspace.scratch_dir().to_path_buf();
        let timing_result = run_single_layer(
            &ctx,
            &func,
            &mut workspace.outputs,
            k,
            &mut index,
            &mut registry,
            &scratch_dir,
            config,
            target_fingerprint,
            &mut target_k,
            &mut target_witness,
        )?;
        total_pairs += timing_result.pairs;
        total_overflow += timing_result.overflow;
        total_spills += timing_result.timing.spill_count;
        total_spill_bytes += timing_result.timing.spill_bytes;

        let form_class_histogram: [u64; NUM_FORM_CLASSES] = index
            .levels
            .get(&k)
            .map(|level| level.form_class_histogram())
            .unwrap_or([0; NUM_FORM_CLASSES]);

        let mut t = timing_result.timing;
        t.form_class_histogram = form_class_histogram;

        per_level_sizes.push((k, t.new_forms));
        per_layer_timing.push(t.clone());

        if config.verbose {
            let layer_elapsed = layer_start.elapsed();
            eprintln!(
                "  cand-ext K={k}: {} pairs → {} new forms \
                 (kernel {}ms, btree {}ms, spill {}ms, merge {}ms, \
                  reg-merge {}ms, arena {}ms, total {}ms, \
                  spills={} spill_bytes={:.2}GB, overflow {})",
                t.pairs,
                t.new_forms,
                t.kernel_ms,
                t.btree_insert_ms,
                t.spill_ms,
                t.merge_ms,
                t.registry_merge_ms,
                t.arena_ms,
                layer_elapsed.as_millis(),
                t.spill_count,
                (t.spill_bytes as f64) / (1u64 << 30) as f64,
                timing_result.overflow,
            );
            let total_forms: u64 = form_class_histogram.iter().sum();
            if total_forms > 0 {
                let mut line = format!("    class k={k} total={total_forms}");
                for (i, &c) in form_class_histogram.iter().enumerate() {
                    line.push_str(&format!(" {}={}", FORM_CLASS_NAMES[i], c));
                }
                eprintln!("{line}");
            }
        }
    }

    Ok(CandidateExtResult {
        per_level_sizes,
        per_layer_timing,
        target_k,
        target_witness,
        total_pairs,
        total_overflow,
        total_spills,
        total_spill_bytes,
        index,
    })
}

/// Per-decomp source bundle — mirrors the in-memory driver's
/// `DecompSrc`. Lives as a top-level struct (not per-call) because
/// `run_single_layer` returns it so the arena-build can borrow from
/// it after the candidate collection phase.
struct DecompSrc<'a> {
    witnesses_a: &'a [u8],
    stride_a: usize,
    witnesses_b: &'a [u8],
    stride_b: usize,
    num_b: u32,
}

/// Aggregate of one layer's work. Returned from `run_single_layer`
/// so `run_candidate_ext_search_with` can roll it up.
struct LayerWork {
    timing: LayerExtTiming,
    pairs: u64,
    overflow: u64,
}

fn run_single_layer(
    ctx: &Arc<CudaContext>,
    func: &CudaFunction,
    outputs: &mut JoinOutputsExt,
    k: u32,
    index: &mut FrontierIndex,
    registry: &mut FpRegistry,
    scratch_dir: &Path,
    config: &CandidateExtConfig,
    target_fingerprint: Option<u128>,
    target_k: &mut Option<u32>,
    target_witness: &mut Option<Vec<u8>>,
) -> Result<LayerWork, String> {
    let mut timing = LayerExtTiming {
        k,
        ..Default::default()
    };
    let mut layer_pairs = 0u64;
    let mut layer_overflow = 0u64;

    // Decomps at this layer. Matches the in-memory driver's
    // enumeration: `(ka, kb)` with `ka + kb + 1 = k`, `ka` odd from 1
    // upward, including `(b, a)` swaps when ka != kb.
    let mut decomps: Vec<(u32, u32)> = Vec::new();
    let mut a = 1u32;
    while 2 * a + 1 <= k {
        let b = k - a - 1;
        decomps.push((a, b));
        if a != b {
            decomps.push((b, a));
        }
        a += 2;
    }

    // Build DecompSrcs up front so the arena-build phase can borrow
    // from the same immutable slice of `index.levels`.
    let mut sources: Vec<DecompSrc> = Vec::with_capacity(decomps.len());
    for &(ka, kb) in &decomps {
        let Some(ra) = index.level(ka) else {
            sources.push(DecompSrc {
                witnesses_a: &[],
                stride_a: 0,
                witnesses_b: &[],
                stride_b: 0,
                num_b: 0,
            });
            continue;
        };
        let Some(rb) = index.level(kb) else {
            sources.push(DecompSrc {
                witnesses_a: &[],
                stride_a: 0,
                witnesses_b: &[],
                stride_b: 0,
                num_b: 0,
            });
            continue;
        };
        sources.push(DecompSrc {
            witnesses_a: &ra.arena,
            stride_a: ra.stride as usize,
            witnesses_b: &rb.arena,
            stride_b: rb.stride as usize,
            num_b: rb.num_forms() as u32,
        });
    }

    // Snapshot the registry into a sorted Vec<u128> for per-insert
    // binary search. At K=17 this is ~1.6 GB; at K=19 ~16 GB — tight
    // but still fits under the 94 GB RAM budget. At K=21+ this will
    // need to change (memmap or a per-batch probe-and-emit pass);
    // the driver doc enumerates the options.
    let registry_load_start = Instant::now();
    let registry_snapshot = registry
        .read_all()
        .map_err(|e| format!("registry snapshot read: {e}"))?;
    // registry_load time is not a timing bucket the external-sort
    // design reserves a label for, so fold into btree_insert_ms
    // — it's paid once per layer regardless.
    timing.btree_insert_ms += registry_load_start.elapsed().as_millis() as u64;

    // B-tree + spill-runs state for this layer.
    let mut tree = EarlyAggBtree::new(config.btree_budget_bytes);
    let mut spill_paths: Vec<PathBuf> = Vec::new();
    let mut spill_seq: u32 = 0;

    // Main decomposition loop: run the kernel, drain the output into
    // the tree, spill when full.
    for (d_idx, _decomp) in decomps.iter().enumerate() {
        let d_idx_u16: u16 = u16::try_from(d_idx)
            .map_err(|_| format!("decomp index {d_idx} exceeds u16 — widen the Entry field."))?;
        let src = &sources[d_idx];
        if src.witnesses_a.is_empty() || src.witnesses_b.is_empty() || src.num_b == 0 {
            continue;
        }
        let num_a_u64 = (src.witnesses_a.len() / src.stride_a) as u64;
        let num_b_u64 = src.num_b as u64;
        if num_a_u64 == 0 || num_b_u64 == 0 {
            continue;
        }

        // `_decomp` (ka, kb) is intentionally unused — decomp sizes are
        // implicit via the DecompSrc strides, not re-derived here.

        let pairs = num_a_u64 * num_b_u64;
        layer_pairs += pairs;

        let kernel_start = Instant::now();
        let (fp_lo, fp_hi, valid, form_class, overflow) = launch_frontier_join_ext(
            ctx,
            func,
            outputs,
            src.witnesses_a,
            src.stride_a as u32,
            num_a_u64,
            src.witnesses_b,
            src.stride_b as u32,
            num_b_u64,
        )?;
        timing.kernel_ms += kernel_start.elapsed().as_millis() as u64;
        layer_overflow += overflow as u64;

        assert_eq!(fp_lo.len(), fp_hi.len());
        assert_eq!(fp_lo.len(), valid.len());
        assert_eq!(fp_lo.len(), form_class.len());

        // Insert into the early-aggregation tree, filtering by the
        // registry snapshot. The snapshot is cloned by capture into
        // the closure; registry_snapshot itself is a move-closure
        // captured from the outer scope via a reference, so no
        // per-insert alloc.
        let insert_start = Instant::now();
        let registry_ref = &registry_snapshot;
        tree.insert_batch(&fp_lo, &fp_hi, &valid, &form_class, d_idx_u16, |fp| {
            registry_ref.binary_search(&fp).is_ok()
        });
        timing.btree_insert_ms += insert_start.elapsed().as_millis() as u64;

        // Spill if over budget.
        if tree.should_spill() {
            let spill_start = Instant::now();
            let path = spill_file_path(scratch_dir, k, spill_seq);
            spill_seq += 1;
            let file = File::create(&path).map_err(|e| format!("spill create {path:?}: {e}"))?;
            let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
            let count = tree
                .spill_sorted(&mut w)
                .map_err(|e| format!("spill write {path:?}: {e}"))?;
            // BufWriter::flush is called inside spill_sorted; the
            // inner File's sync_all durability is skipped — on a
            // crash the spill file may be partial but the next
            // run's fresh scratch dir would drop it anyway, so no
            // correctness cost.
            let bytes_written = (count * super::btree::ENTRY_BYTES) as u64
                + super::spill::SPILL_HEADER_BYTES as u64;
            timing.spill_ms += spill_start.elapsed().as_millis() as u64;
            timing.spill_count += 1;
            timing.spill_bytes += bytes_written;
            spill_paths.push(path);
        }
    }

    // Layer-end: drain any residue into a Vec, open the spill files
    // as SpillRuns, and k-way merge into a single fp-sorted stream
    // that we pipe through the registry merge.
    let merge_start = Instant::now();
    let hot_residue = tree.drain_sorted();
    let mut runs: Vec<SpillRun> = Vec::with_capacity(spill_paths.len());
    for p in &spill_paths {
        runs.push(SpillRun::open(p).map_err(|e| format!("SpillRun::open {p:?}: {e}"))?);
    }

    // We need TWO consumers of the merged stream: the registry
    // merge + the downstream arena-build (if we want the target hit
    // reconstructed). To avoid a two-pass merge the driver
    // materialises the merged stream into a Vec<Entry> here. At K=17
    // the merged stream is at most |R_17_unique| ≈ 10⁸ × 24 B ≈
    // 2.4 GB, well under the 94 GB budget.
    let mut merged: Vec<Entry> = Vec::new();
    let merged_emitted = kway_merge(&mut runs, hot_residue, |e| merged.push(e))
        .map_err(|e| format!("k-way merge: {e}"))?;
    timing.merge_ms += merge_start.elapsed().as_millis() as u64;
    let _ = merged_emitted;

    // Registry merge: feed the merged stream into
    // `registry.merge_layer`. The registry writes a novel file to
    // disk that we then reload for arena-building. This could be
    // optimised by a single-pass arena-build on the fly; keep it
    // staged here so the phases are discoverable.
    let reg_start = Instant::now();
    let (novel_count, novel_path) = registry
        .merge_layer(k, merged.into_iter())
        .map_err(|e| format!("registry merge: {e}"))?;
    timing.registry_merge_ms += reg_start.elapsed().as_millis() as u64;
    timing.new_forms = novel_count as u32;

    // Reload the novel entries. At K=17 this is ~10⁸ × 24 B ≈
    // 2.4 GB; at K=19 ~10⁹ × 24 B ≈ 24 GB (still under budget).
    let novel_entries = read_novel_file(&novel_path)
        .map_err(|e| format!("novel-file reload {novel_path:?}: {e}"))?;

    // Target hit check.
    if let Some(target_fp) = target_fingerprint {
        if target_k.is_none() {
            if let Some(entry) = novel_entries.iter().find(|e| e.fp == target_fp) {
                *target_k = Some(k);
                let src = &sources[entry.d_idx as usize];
                if src.num_b > 0 {
                    let i = (entry.pair_idx as usize) / src.num_b as usize;
                    let j = (entry.pair_idx as usize) % src.num_b as usize;
                    let wa = &src.witnesses_a[i * src.stride_a..(i + 1) * src.stride_a];
                    let wb = &src.witnesses_b[j * src.stride_b..(j + 1) * src.stride_b];
                    let mut w = Vec::with_capacity(wa.len() + wb.len() + 1);
                    w.extend_from_slice(wa);
                    w.extend_from_slice(wb);
                    w.push(OP_EML_WITNESS);
                    *target_witness = Some(w);
                }
            }
        }
    }

    // Arena build. In parallel: fill witnesses for each novel entry.
    let arena_start = Instant::now();
    let stride = k as usize;
    let n_new = novel_entries.len();
    let mut arena: Vec<u8> = vec![0u8; n_new * stride];
    arena
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(out_idx, out_slice)| {
            let entry = &novel_entries[out_idx];
            let src = &sources[entry.d_idx as usize];
            if src.num_b == 0 {
                // Defensive: an empty source should not produce
                // entries — but a silent bad index would corrupt
                // the arena. Zero-fill matches the default and
                // leaves the validation to the set-identity test.
                return;
            }
            let i = (entry.pair_idx as usize) / src.num_b as usize;
            let j = (entry.pair_idx as usize) % src.num_b as usize;
            let wa = &src.witnesses_a[i * src.stride_a..(i + 1) * src.stride_a];
            let wb = &src.witnesses_b[j * src.stride_b..(j + 1) * src.stride_b];
            out_slice[..wa.len()].copy_from_slice(wa);
            out_slice[wa.len()..wa.len() + wb.len()].copy_from_slice(wb);
            out_slice[wa.len() + wb.len()] = OP_EML_WITNESS;
        });
    timing.arena_ms += arena_start.elapsed().as_millis() as u64;

    // Install the layer. The fps field of the FrontierLevel must be
    // sorted ascending — novel_entries already are (novel file is
    // written in merge order). form_classes track the same order.
    let fps_sorted: Vec<u128> = novel_entries.iter().map(|e| e.fp).collect();
    let form_classes_sorted: Vec<u8> = novel_entries.iter().map(|e| e.form_class).collect();

    // Explicit drop: `sources` held `&index.levels[..].arena`
    // immutable borrows; we're about to mutably borrow `index` for
    // the `all_fps` assign + `levels.insert`. NLL would usually
    // observe `sources` as unused past the arena-build, but the
    // explicit drop makes the intent obvious and survives future
    // refactors that thread `sources` further down.
    drop(sources);

    // Update the in-memory index.all_fps so subsequent layers can
    // binary-search it directly (via the `index.seed_from_leaves`
    // invariant). The streaming registry remains the disk source of
    // truth, but the in-memory snapshot is also kept so set-identity
    // tests can compare against the in-memory driver.
    let registry_merged = registry
        .read_all()
        .map_err(|e| format!("post-merge registry read: {e}"))?;
    index.all_fps = registry_merged;

    index.levels.insert(
        k,
        FrontierLevel {
            arena,
            stride: k,
            fps: fps_sorted,
            form_classes: form_classes_sorted,
        },
    );

    timing.pairs = layer_pairs;

    // Clean up this layer's spill files (they've been merged into
    // the registry + novel file). If the caller wants to retain
    // them for post-mortem they should copy them before returning.
    for r in runs {
        let _ = r.remove();
    }
    // Novel file is also cleaned now — we've loaded its contents.
    let _ = std::fs::remove_file(&novel_path);

    Ok(LayerWork {
        timing,
        pairs: layer_pairs,
        overflow: layer_overflow,
    })
}

/// Small collection helper — a diagnostic dump of the current
/// registry state for debugging. Not used by the main driver;
/// exposed so integration tests can assert on registry consistency.
pub fn dump_registry(registry: &FpRegistry) -> io::Result<HashMap<String, u64>> {
    let mut stats = HashMap::new();
    stats.insert("entry_count".into(), registry.entry_count());
    stats.insert("size_bytes".into(), registry.size_bytes());
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_creates_and_cleans_up_scratch_dir() {
        let cfg = CandidateExtConfig::default();
        let path = {
            let ws = CandidateExtWorkspace::new(&cfg).unwrap();
            let p = ws.scratch_dir().to_path_buf();
            assert!(p.exists());
            p
        };
        // Dropped — directory should be gone.
        assert!(!path.exists());
    }

    #[test]
    fn user_scratch_dir_is_not_removed() {
        let tmp = {
            let mut p = std::env::temp_dir();
            p.push(format!(
                "cand_ext_user_dir_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&p).unwrap();
            p
        };
        let cfg = CandidateExtConfig {
            scratch_dir: Some(tmp.clone()),
            ..Default::default()
        };
        {
            let _ws = CandidateExtWorkspace::new(&cfg).unwrap();
        }
        // User-provided dir should survive workspace drop.
        assert!(tmp.exists());
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn layer_ext_timing_rollup_into_layer_timing() {
        let t = LayerExtTiming {
            k: 9,
            pairs: 1000,
            kernel_ms: 10,
            btree_insert_ms: 5,
            spill_ms: 7,
            merge_ms: 3,
            registry_merge_ms: 4,
            arena_ms: 2,
            new_forms: 500,
            spill_count: 2,
            spill_bytes: 1024,
            form_class_histogram: [100, 50, 25, 0, 0, 0],
        };
        let lt = t.as_layer_timing();
        assert_eq!(lt.k, 9);
        assert_eq!(lt.kernel_ms, 10);
        assert_eq!(lt.dedup_ms, 5 + 7 + 3);
        assert_eq!(lt.merge_ms, 4); // registry_merge_ms → merge_ms in the projection
        assert_eq!(lt.arena_ms, 2);
        assert_eq!(lt.new_forms, 500);
    }
}
