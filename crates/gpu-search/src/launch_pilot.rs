//! Pilot launcher: estimates |R(K)| — the count of distinct canonical
//! forms reachable by trees of leaf count (K+1)/2 under the current
//! canonicalization theory.
//!
//! Launches `pilot_fingerprint_kernel_*_batched`, copies all per-thread
//! fingerprints back to the host, sorts + dedups, and reports the
//! cardinality. Device output is 17 B/thread (u64 fp_lo + u64 fp_hi
//! + u8 valid); at K=17 with 375M trees that's ~6.4 GB per 128-bit
//! fingerprint buffer. The host `FxHashSet<u128>` reaches a similar
//! footprint before dedup, so K>~17 wants more RAM than this box
//! ships; the `MAX_PILOT_TREES` guard below clamps to 2e9 trees.
//!
//! Separate from `launch_rewrite.rs` because the kernel signatures
//! differ (no target_id, fingerprints instead of hits) and the failure
//! modes are different (overflow reporting is informational; there's
//! no notion of "hits").

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use rustc_hash::FxHashSet;

use crate::bytecode;
use expr_dag::Base;

/// Result of a single pilot run.
pub struct PilotResult {
    /// K value (odd; = 2 * num_leaves - 1).
    pub k: u32,
    /// Total candidate trees enumerated (shapes × assignments).
    pub total_trees: u64,
    /// Count of distinct non-sentinel fingerprints.
    pub unique_forms: u64,
    /// Count of threads that hit Undef (valid, but canonical form = Undef).
    pub undef_count: u64,
    /// Count of threads that overflowed their per-thread pool.
    pub overflow_count: u64,
}

/// Result of a raw pilot run: per-thread fingerprints and validity.
///
/// **This is an unstable, test-only API.** Production callers
/// should use [`gpu_pilot_at_k`] which returns aggregate counts.
/// This type exists because the `kernel_hash_crosscheck`
/// integration test needs bit-exact per-tree fingerprints to
/// cross-check GPU and host hashing; no other caller should depend
/// on it. Subject to removal or breaking change without notice.
///
/// If you're using this outside a test, you probably want
/// [`PilotResult`] instead.
pub struct RawPilotResult {
    pub k: u32,
    pub total_trees: u64,
    /// Per-thread fingerprints (u128). Only meaningful when
    /// `valid[i] == 1`.
    pub fingerprints: Vec<u128>,
    pub valid: Vec<u8>,
    pub overflow_count: u64,
}

/// Run the pilot kernel at a single K. Returns |R(K)| and diagnostics.
pub fn gpu_pilot_at_k(
    k: u32,
    base: &dyn Base,
    is_binary: bool,
    catalan: &[u64],
) -> Result<PilotResult, String> {
    let num_leaves = (k + 1) / 2;
    let n = num_leaves as usize;
    let num_shapes_u64 = catalan[n - 1];
    if num_shapes_u64 > u32::MAX as u64 {
        return Err(format!(
            "Number of shapes ({num_shapes_u64}) exceeds u32::MAX at K={k}."
        ));
    }
    let num_shapes = num_shapes_u64 as u32;

    let leaves = if is_binary {
        base.leaves()
    } else {
        base.unary_leaves()
    };
    let num_types = leaves.len() as u64;
    let assignments_per_shape = num_types.pow(num_leaves);

    let total_trees = (num_shapes as u64)
        .checked_mul(assignments_per_shape)
        .ok_or_else(|| format!("total thread count overflows u64 at K={k}"))?;

    // Guard against a silly run that would OOM the host. At u64 per
    // thread, 2e9 threads = 16 GB — stop before that; the user can
    // raise the cap if they really want K≥21 pilots.
    const MAX_PILOT_TREES: u64 = 2_000_000_000;
    if total_trees > MAX_PILOT_TREES {
        return Err(format!(
            "K={k} has {total_trees} candidate trees; exceeds pilot cap \
             MAX_PILOT_TREES={MAX_PILOT_TREES}. Raise if you have the RAM."
        ));
    }

    let kernel_name = if is_binary {
        crate::kernels::PILOT_BINARY
    } else {
        crate::kernels::PILOT_UNARY
    };

    eprintln!(
        "  pilot K={k}: {num_shapes} shapes × {assignments_per_shape} assignments \
         = {total_trees} candidate trees"
    );

    let all_bytecodes = bytecode::compile_all_shapes(base.arity(), num_leaves, catalan);
    let num_instrs = all_bytecodes.first().map_or(0, |bc| bc.len()) as u32;
    let packed_bytecodes: Vec<u8> = all_bytecodes
        .iter()
        .flat_map(|bc| bc.iter().copied())
        .collect();

    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;

    unsafe {
        use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
        let result = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1536);
        if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(format!("Failed to set CUDA stack size: {result:?}"));
        }
    }

    let stream = ctx.default_stream();

    // Launcher-specific env var so the pilot PTX override doesn't
    // collide with the search or frontier launchers.
    let ptx = if let Ok(path) = std::env::var("KERNEL_PTX_PILOT") {
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read KERNEL_PTX_PILOT={path}: {e}"))?;
        Ptx::from_src(src)
    } else {
        Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/kernel_pilot.ptx")))
    };
    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("PTX load failed: {e}"))?;
    let func = module
        .load_function(kernel_name)
        .map_err(|e| format!("kernel '{kernel_name}' not found: {e}"))?;

    let d_bytecodes = stream
        .memcpy_stod(&packed_bytecodes)
        .map_err(|e| format!("bytecode upload failed: {e}"))?;

    let mut d_fp_lo: CudaSlice<u64> = stream
        .alloc_zeros(total_trees as usize)
        .map_err(|e| format!("fp_lo buffer alloc failed: {e}"))?;
    let mut d_fp_hi: CudaSlice<u64> = stream
        .alloc_zeros(total_trees as usize)
        .map_err(|e| format!("fp_hi buffer alloc failed: {e}"))?;
    let mut d_valid: CudaSlice<u8> = stream
        .alloc_zeros(total_trees as usize)
        .map_err(|e| format!("valid buffer alloc failed: {e}"))?;
    let mut d_overflow: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("overflow counter alloc failed: {e}"))?;

    let block_size = 256u32;
    let grid = (total_trees + block_size as u64 - 1) / block_size as u64;
    if grid > u32::MAX as u64 {
        return Err(format!("grid size {grid} > u32::MAX at K={k}"));
    }
    let cfg = LaunchConfig {
        grid_dim: (grid as u32, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_bytecodes)
            .arg(&num_instrs)
            .arg(&(num_leaves as u32))
            .arg(&num_shapes)
            .arg(&assignments_per_shape)
            .arg(&mut d_fp_lo)
            .arg(&mut d_fp_hi)
            .arg(&mut d_valid)
            .arg(&mut d_overflow)
            .launch(cfg)
            .map_err(|e| format!("pilot kernel launch failed at K={k}: {e}"))?;
    }

    let fp_lo = stream
        .memcpy_dtov(&d_fp_lo)
        .map_err(|e| format!("fp_lo D→H failed: {e}"))?;
    let fp_hi = stream
        .memcpy_dtov(&d_fp_hi)
        .map_err(|e| format!("fp_hi D→H failed: {e}"))?;
    let valid = stream
        .memcpy_dtov(&d_valid)
        .map_err(|e| format!("valid D→H failed: {e}"))?;
    let overflow = stream
        .memcpy_dtov(&d_overflow)
        .map_err(|e| format!("overflow D→H failed: {e}"))?;

    // Defense-in-depth: the parallel output buffers must all have
    // the same length. A mismatch would point at a cudarc/kernel
    // binding bug — silent truncation during .zip() would produce
    // wrong |R_k| counts without any visible error.
    assert_eq!(fp_lo.len(), fp_hi.len());
    assert_eq!(fp_lo.len(), valid.len());

    let overflow_count = overflow[0] as u64;
    let mut unique: FxHashSet<u128> = FxHashSet::default();
    unique.reserve(fp_lo.len() / 4);
    let mut invalid_count = 0u64;
    for i in 0..fp_lo.len() {
        if valid[i] == 0 {
            invalid_count += 1;
        } else {
            let fp = (fp_hi[i] as u128) << 64 | (fp_lo[i] as u128);
            unique.insert(fp);
        }
    }
    // Kernel contract: every thread that increments overflow_count
    // also writes valid=0, so overflow_count ≤ invalid_count must
    // hold. If the kernel ever breaks this, saturating_sub below
    // would silently mask the inconsistency and report a bogus
    // undef_count — surface the violation loudly in debug builds.
    debug_assert!(
        overflow_count <= invalid_count,
        "kernel contract violated: overflow_count={overflow_count} > invalid_count={invalid_count}"
    );
    let undef_only = invalid_count.saturating_sub(overflow_count);

    Ok(PilotResult {
        k,
        total_trees,
        unique_forms: unique.len() as u64,
        undef_count: undef_only,
        overflow_count,
    })
}

/// Return per-thread fingerprints and valid flags.
///
/// **Unstable, test-only API.** Production callers should use
/// [`gpu_pilot_at_k`]. Exists so `kernel_hash_crosscheck` can
/// cross-check GPU vs host hashing; memory budget is capped at 1M
/// trees (raise the cap here if a test needs more).
pub fn gpu_pilot_raw(
    k: u32,
    base: &dyn Base,
    is_binary: bool,
    catalan: &[u64],
) -> Result<RawPilotResult, String> {
    let num_leaves = (k + 1) / 2;
    let n = num_leaves as usize;
    let num_shapes_u64 = catalan[n - 1];
    if num_shapes_u64 > u32::MAX as u64 {
        return Err(format!(
            "Number of shapes ({num_shapes_u64}) exceeds u32::MAX at K={k}."
        ));
    }
    let num_shapes = num_shapes_u64 as u32;
    let leaves = if is_binary {
        base.leaves()
    } else {
        base.unary_leaves()
    };
    let num_types = leaves.len() as u64;
    let assignments_per_shape = num_types.pow(num_leaves);
    let total_trees = (num_shapes as u64)
        .checked_mul(assignments_per_shape)
        .ok_or_else(|| format!("total thread count overflows u64 at K={k}"))?;

    // Size guard — raw mode is for tests only; don't accept large K.
    if total_trees > 1_000_000 {
        return Err(format!(
            "gpu_pilot_raw: {total_trees} trees exceeds 1M cap — \
             use gpu_pilot_at_k for aggregate results at larger K."
        ));
    }

    let kernel_name = if is_binary {
        crate::kernels::PILOT_BINARY
    } else {
        crate::kernels::PILOT_UNARY
    };

    let all_bytecodes = bytecode::compile_all_shapes(base.arity(), num_leaves, catalan);
    let num_instrs = all_bytecodes.first().map_or(0, |bc| bc.len()) as u32;
    let packed_bytecodes: Vec<u8> = all_bytecodes
        .iter()
        .flat_map(|bc| bc.iter().copied())
        .collect();

    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;
    unsafe {
        use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
        let _ = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1536);
    }
    let stream = ctx.default_stream();
    let ptx = if let Ok(path) = std::env::var("KERNEL_PTX_PILOT") {
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read KERNEL_PTX_PILOT={path}: {e}"))?;
        Ptx::from_src(src)
    } else {
        Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/kernel_pilot.ptx")))
    };
    let module = ctx.load_module(ptx).map_err(|e| format!("PTX load: {e}"))?;
    let func = module
        .load_function(kernel_name)
        .map_err(|e| format!("kernel '{kernel_name}' not found: {e}"))?;

    let d_bytecodes = stream
        .memcpy_stod(&packed_bytecodes)
        .map_err(|e| format!("bytecode upload: {e}"))?;
    let mut d_fp_lo: CudaSlice<u64> = stream
        .alloc_zeros(total_trees as usize)
        .map_err(|e| format!("fp_lo alloc: {e}"))?;
    let mut d_fp_hi: CudaSlice<u64> = stream
        .alloc_zeros(total_trees as usize)
        .map_err(|e| format!("fp_hi alloc: {e}"))?;
    let mut d_valid: CudaSlice<u8> = stream
        .alloc_zeros(total_trees as usize)
        .map_err(|e| format!("valid alloc: {e}"))?;
    let mut d_overflow: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("overflow alloc: {e}"))?;

    let block_size = 256u32;
    let grid = (total_trees + block_size as u64 - 1) / block_size as u64;
    let cfg = LaunchConfig {
        grid_dim: (grid as u32, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_bytecodes)
            .arg(&num_instrs)
            .arg(&(num_leaves as u32))
            .arg(&num_shapes)
            .arg(&assignments_per_shape)
            .arg(&mut d_fp_lo)
            .arg(&mut d_fp_hi)
            .arg(&mut d_valid)
            .arg(&mut d_overflow)
            .launch(cfg)
            .map_err(|e| format!("pilot launch: {e}"))?;
    }

    let fp_lo = stream.memcpy_dtov(&d_fp_lo).map_err(|e| format!("{e}"))?;
    let fp_hi = stream.memcpy_dtov(&d_fp_hi).map_err(|e| format!("{e}"))?;
    let valid = stream.memcpy_dtov(&d_valid).map_err(|e| format!("{e}"))?;
    let overflow = stream
        .memcpy_dtov(&d_overflow)
        .map_err(|e| format!("{e}"))?;

    assert_eq!(fp_lo.len(), fp_hi.len());
    assert_eq!(fp_lo.len(), valid.len());

    let fingerprints: Vec<u128> = fp_lo
        .iter()
        .zip(fp_hi.iter())
        .map(|(&lo, &hi)| (hi as u128) << 64 | (lo as u128))
        .collect();
    Ok(RawPilotResult {
        k,
        total_trees,
        fingerprints,
        valid,
        overflow_count: overflow[0] as u64,
    })
}
