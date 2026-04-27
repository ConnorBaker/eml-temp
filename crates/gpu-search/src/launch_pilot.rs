//! Pilot launcher: estimates |R(K)| — the count of distinct canonical
//! forms reachable by trees at total node count K under the current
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
use rustc_hash::FxHashSet;

use crate::bytecode;
use crate::launch_common::{ensure_num_leaves_supported, k_to_internal_and_leaves};
use crate::module_image::{PILOT, TT_PILOT, load_kernel_module};
use expr_dag::Base;

#[derive(Clone, Copy)]
struct PilotKernelSpec {
    base_name: &'static str,
    target_vars: usize,
    module_spec: &'static crate::module_image::KernelModuleSpec,
    kernel_name: &'static str,
}

const PILOT_KERNEL_SPECS: &[PilotKernelSpec] = &[
    PilotKernelSpec {
        base_name: "eml",
        target_vars: 1,
        module_spec: &PILOT,
        kernel_name: crate::kernels::PILOT_UNARY,
    },
    PilotKernelSpec {
        base_name: "eml",
        target_vars: 2,
        module_spec: &PILOT,
        kernel_name: crate::kernels::PILOT_BINARY,
    },
    PilotKernelSpec {
        base_name: "tt",
        target_vars: 1,
        module_spec: &TT_PILOT,
        kernel_name: crate::kernels::TT_PILOT_UNARY,
    },
    PilotKernelSpec {
        base_name: "tt",
        target_vars: 2,
        module_spec: &TT_PILOT,
        kernel_name: crate::kernels::TT_PILOT_BINARY,
    },
    PilotKernelSpec {
        base_name: "tt",
        target_vars: 3,
        module_spec: &TT_PILOT,
        kernel_name: crate::kernels::TT_PILOT_VARS3,
    },
];

/// Result of a single pilot run.
pub struct PilotResult {
    /// Total tree node count. For arity `m`, valid values satisfy
    /// `K = m * num_internal + 1`.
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

struct PilotLaunchPlan {
    arity: usize,
    num_leaves: u32,
    num_shapes: u32,
    assignments_per_shape: u64,
    total_trees: u64,
    module_spec: &'static crate::module_image::KernelModuleSpec,
    kernel_name: &'static str,
}

fn pilot_kernel_for(
    base: &dyn Base,
    target_vars: usize,
) -> Result<(&'static crate::module_image::KernelModuleSpec, &'static str), String> {
    let base_name = base.name();
    if let Some(spec) = PILOT_KERNEL_SPECS
        .iter()
        .find(|spec| spec.base_name == base_name && spec.target_vars == target_vars)
    {
        return Ok((spec.module_spec, spec.kernel_name));
    }

    let supported_for_base: Vec<_> = PILOT_KERNEL_SPECS
        .iter()
        .filter(|spec| spec.base_name == base_name)
        .map(|spec| spec.target_vars.to_string())
        .collect();
    if supported_for_base.is_empty() {
        return Err(format!(
            "pilot kernel has no image for base '{base_name}'. Supported GPU bases: eml, tt."
        ));
    }

    Err(format!(
        "pilot for base '{base_name}' supports target_vars={}; got {target_vars}",
        supported_for_base.join(", ")
    ))
}

fn plan_pilot_launch(
    k: u32,
    base: &dyn Base,
    target_vars: usize,
    shape_counts: &[u64],
) -> Result<PilotLaunchPlan, String> {
    let arity = base.arity();
    let (num_internal, num_leaves) = k_to_internal_and_leaves(k, arity)?;
    ensure_num_leaves_supported("pilot", base.name(), k, num_leaves)?;

    let num_shapes_u64 = *shape_counts.get(num_internal).ok_or_else(|| {
        format!(
            "shape-count table too short for base '{}' at K={k}: need index {num_internal}",
            base.name()
        )
    })?;
    if num_shapes_u64 > u32::MAX as u64 {
        return Err(format!(
            "Number of shapes ({num_shapes_u64}) exceeds u32::MAX at K={k}."
        ));
    }
    let num_shapes = num_shapes_u64 as u32;

    let (module_spec, kernel_name) = pilot_kernel_for(base, target_vars)?;
    let leaves = base.leaves_for(target_vars);
    let num_types = leaves.len() as u64;
    let assignments_per_shape = num_types
        .checked_pow(num_leaves)
        .ok_or_else(|| format!("assignments_per_shape overflows u64 at K={k}"))?;
    let total_trees = (num_shapes as u64)
        .checked_mul(assignments_per_shape)
        .ok_or_else(|| format!("total thread count overflows u64 at K={k}"))?;

    Ok(PilotLaunchPlan {
        arity,
        num_leaves,
        num_shapes,
        assignments_per_shape,
        total_trees,
        module_spec,
        kernel_name,
    })
}

fn packed_shape_bytecodes(plan: &PilotLaunchPlan, shape_counts: &[u64]) -> (u32, Vec<u8>) {
    bytecode::compile_all_shapes_packed(plan.arity, plan.num_leaves, shape_counts)
}

/// Run the pilot kernel at a single K. Returns |R(K)| and diagnostics.
pub fn gpu_pilot_at_k(
    k: u32,
    base: &dyn Base,
    target_vars: usize,
    shape_counts: &[u64],
) -> Result<PilotResult, String> {
    let plan = plan_pilot_launch(k, base, target_vars, shape_counts)?;

    // Guard against a silly run that would OOM the host. At u64 per
    // thread, 2e9 threads = 16 GB — stop before that; the user can
    // raise the cap if they really want K≥21 pilots.
    const MAX_PILOT_TREES: u64 = 2_000_000_000;
    if plan.total_trees > MAX_PILOT_TREES {
        return Err(format!(
            "K={k} has {} candidate trees; exceeds pilot cap \
             MAX_PILOT_TREES={MAX_PILOT_TREES}. Raise if you have the RAM.",
            plan.total_trees
        ));
    }

    eprintln!(
        "  pilot base={} K={k}: {} shapes × {} assignments = {} candidate trees",
        base.name(),
        plan.num_shapes,
        plan.assignments_per_shape,
        plan.total_trees
    );

    let (num_instrs, packed_bytecodes) = packed_shape_bytecodes(&plan, shape_counts);

    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;

    unsafe {
        use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
        let result = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1536);
        if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(format!("Failed to set CUDA stack size: {result:?}"));
        }
    }

    let stream = ctx.default_stream();

    let module = load_kernel_module(&ctx, plan.module_spec)?;
    let func = module
        .load_function(plan.kernel_name)
        .map_err(|e| format!("kernel '{}' not found: {e}", plan.kernel_name))?;

    let d_bytecodes = stream
        .memcpy_stod(&packed_bytecodes)
        .map_err(|e| format!("bytecode upload failed: {e}"))?;

    let mut d_fp_lo: CudaSlice<u64> = stream
        .alloc_zeros(plan.total_trees as usize)
        .map_err(|e| format!("fp_lo buffer alloc failed: {e}"))?;
    let mut d_fp_hi: CudaSlice<u64> = stream
        .alloc_zeros(plan.total_trees as usize)
        .map_err(|e| format!("fp_hi buffer alloc failed: {e}"))?;
    let mut d_valid: CudaSlice<u8> = stream
        .alloc_zeros(plan.total_trees as usize)
        .map_err(|e| format!("valid buffer alloc failed: {e}"))?;
    let mut d_overflow: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("overflow counter alloc failed: {e}"))?;

    let block_size = 256u32;
    let grid = (plan.total_trees + block_size as u64 - 1) / block_size as u64;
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
            .arg(&plan.num_leaves)
            .arg(&plan.num_shapes)
            .arg(&plan.assignments_per_shape)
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
        total_trees: plan.total_trees,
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
    target_vars: usize,
    shape_counts: &[u64],
) -> Result<RawPilotResult, String> {
    let plan = plan_pilot_launch(k, base, target_vars, shape_counts)?;

    // Size guard — raw mode is for tests only; don't accept large K.
    if plan.total_trees > 1_000_000 {
        return Err(format!(
            "gpu_pilot_raw: {} trees exceeds 1M cap — use gpu_pilot_at_k \
             for aggregate results at larger K.",
            plan.total_trees
        ));
    }

    let (num_instrs, packed_bytecodes) = packed_shape_bytecodes(&plan, shape_counts);

    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;
    unsafe {
        use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
        let _ = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1536);
    }
    let stream = ctx.default_stream();
    let module = load_kernel_module(&ctx, plan.module_spec)?;
    let func = module
        .load_function(plan.kernel_name)
        .map_err(|e| format!("kernel '{}' not found: {e}", plan.kernel_name))?;

    let d_bytecodes = stream
        .memcpy_stod(&packed_bytecodes)
        .map_err(|e| format!("bytecode upload: {e}"))?;
    let mut d_fp_lo: CudaSlice<u64> = stream
        .alloc_zeros(plan.total_trees as usize)
        .map_err(|e| format!("fp_lo alloc: {e}"))?;
    let mut d_fp_hi: CudaSlice<u64> = stream
        .alloc_zeros(plan.total_trees as usize)
        .map_err(|e| format!("fp_hi alloc: {e}"))?;
    let mut d_valid: CudaSlice<u8> = stream
        .alloc_zeros(plan.total_trees as usize)
        .map_err(|e| format!("valid alloc: {e}"))?;
    let mut d_overflow: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("overflow alloc: {e}"))?;

    let block_size = 256u32;
    let grid = (plan.total_trees + block_size as u64 - 1) / block_size as u64;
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
            .arg(&plan.num_leaves)
            .arg(&plan.num_shapes)
            .arg(&plan.assignments_per_shape)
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
        total_trees: plan.total_trees,
        fingerprints,
        valid,
        overflow_count: overflow[0] as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pilot_plan_uses_arity_aware_tt_shape_counts() {
        let shapes = bytecode::fuss_catalan_table(3, 4);
        let plan = plan_pilot_launch(7, &expr_dag::Tt, 2, &shapes).unwrap();
        assert_eq!(plan.arity, 3);
        assert_eq!(plan.num_leaves, 5);
        assert_eq!(plan.num_shapes, 3);
        assert_eq!(plan.assignments_per_shape, 4u64.pow(5));
        assert_eq!(plan.total_trees, 3 * 4u64.pow(5));
    }

    #[test]
    fn pilot_plan_rejects_invalid_tt_k_values() {
        let shapes = bytecode::fuss_catalan_table(3, 4);
        assert!(plan_pilot_launch(2, &expr_dag::Tt, 2, &shapes).is_err());
        assert!(plan_pilot_launch(3, &expr_dag::Tt, 2, &shapes).is_err());
        assert!(plan_pilot_launch(5, &expr_dag::Tt, 2, &shapes).is_err());
    }

    #[test]
    fn pilot_plan_supports_tt_three_variable_leaf_alphabet() {
        let shapes = bytecode::fuss_catalan_table(3, 1);
        let plan = plan_pilot_launch(4, &expr_dag::Tt, 3, &shapes).unwrap();
        assert_eq!(plan.num_leaves, 3);
        assert_eq!(plan.assignments_per_shape, 5u64.pow(3));
        assert_eq!(plan.kernel_name, crate::kernels::TT_PILOT_VARS3);
    }
}
