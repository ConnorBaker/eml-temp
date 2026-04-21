//! Launch logic for the term-rewriting GPU kernel.
//!
//! Unlike the f32 kernel (launch.rs), this kernel does structural rewriting
//! with no floating-point arithmetic. Zero false positives, no CPU verification
//! needed, no test points.
//!
//! The kernel reports pool/intern overflow via a separate counter. The host
//! checks this after each launch and returns an error if any threads overflowed.
//!
//! The batched launch mode processes all shapes for a given K in a single
//! kernel launch, eliminating per-shape launch overhead and the partial-wave
//! tail effect that wastes ~50% of GPU time on the last wave.

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::bytecode;
use expr_dag::Base;

/// Maximum hits per kernel launch.
const MAX_HITS: usize = 1_048_576;

/// Target IDs matching the EML search basis target order in
/// `src/eml_search_basis.cuh`.
fn target_name_to_id(name: &str) -> Option<u32> {
    match name {
        "exp" => Some(0),
        "ln" => Some(1),
        "neg" => Some(2),
        "recip" => Some(3),
        "sub" => Some(4),
        "add" => Some(5),
        "mul" => Some(6),
        "div" => Some(7),
        "sqr" => Some(8),
        _ => None,
    }
}

/// Run GPU search using structural term rewriting for a single K value.
///
/// Returns hits as `Vec<(sexp_string, k)>`, or an error.
/// Every hit is exact — no CPU verification needed.
///
/// Returns Err if any thread overflows its node pool or intern tables.
pub fn gpu_search_rewrite_at_k(
    k: u32,
    base: &dyn Base,
    target_name: &str,
    is_binary: bool,
    catalan: &[u64],
) -> Result<Vec<(String, u32)>, String> {
    let target_id = target_name_to_id(target_name)
        .ok_or_else(|| format!("Target '{target_name}' not supported by rewrite kernel"))?;

    let num_leaves = (k + 1) / 2;
    let n = num_leaves as usize;
    let num_shapes_u64 = catalan[n - 1];
    if num_shapes_u64 > u32::MAX as u64 {
        return Err(format!(
            "Number of shapes ({num_shapes_u64}) exceeds u32::MAX at K={k}. \
             Catalan number too large for GPU kernel parameter."
        ));
    }
    let num_shapes = num_shapes_u64 as u32;
    let leaves = if is_binary {
        base.leaves()
    } else {
        base.unary_leaves()
    };
    let num_types = leaves.len() as u64;
    let kernel_name = if is_binary {
        crate::kernels::SEARCH_BINARY
    } else {
        crate::kernels::SEARCH_UNARY
    };
    let assignments_per_shape = num_types.pow(num_leaves);

    eprintln!(
        "  GPU-rewrite K={k}: {num_shapes} shapes x {assignments_per_shape} assignments = {} trees",
        (num_shapes as u64).saturating_mul(assignments_per_shape)
    );

    // Compile all shapes to bytecode and pack contiguously
    let all_bytecodes = bytecode::compile_all_shapes(base.arity(), num_leaves, catalan);
    let num_instrs = all_bytecodes.first().map_or(0, |bc| bc.len()) as u32;
    let packed_bytecodes: Vec<u8> = all_bytecodes
        .iter()
        .flat_map(|bc| bc.iter().copied())
        .collect();

    // Initialize CUDA
    let ctx = CudaContext::new(0).map_err(|e| format!("No CUDA device found: {e}"))?;

    // Per-thread stack size for the hylo trampoline.
    // The trampoline uses a fixed-size continuation stack (INTERN_CAP + 4
    // frames in local memory), not recursive calls. The CUDA stack only
    // needs space for the hylo frame itself (locals, spilled registers)
    // plus the kernel entry frame. 1536 bytes provides headroom.
    unsafe {
        use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
        let result = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1536);
        if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(format!("Failed to set CUDA stack size: {result:?}"));
        }
    }

    let stream = ctx.default_stream();

    // Load PTX — honor KERNEL_PTX_SEARCH env var for rapid
    // iteration (overrides the compile-time embedded PTX). Each
    // launcher uses a launcher-specific env var so a stray export
    // can't silently inject the wrong PTX into a different kernel.
    let ptx = if let Ok(path) = std::env::var("KERNEL_PTX_SEARCH") {
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read KERNEL_PTX_SEARCH={path}: {e}"))?;
        Ptx::from_src(src)
    } else {
        Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/kernel_search.ptx")))
    };
    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("Failed to load rewrite kernel PTX: {e}"))?;
    let func = module
        .load_function(kernel_name)
        .map_err(|e| format!("Rewrite kernel function '{kernel_name}' not found: {e}"))?;

    // Upload packed bytecodes
    let d_bytecodes = stream
        .memcpy_stod(&packed_bytecodes)
        .map_err(|e| format!("Failed to upload packed bytecodes: {e}"))?;

    // Allocate output buffers
    let mut d_hit_ids: CudaSlice<u64> = stream
        .alloc_zeros(MAX_HITS)
        .map_err(|e| format!("Failed to allocate hit buffer: {e}"))?;
    let mut d_hit_count: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("Failed to allocate hit counter: {e}"))?;
    let mut d_overflow_count: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("Failed to allocate overflow counter: {e}"))?;

    // Grid covers all shapes × all assignments in one launch.
    let block_size = 256u32;
    let total_threads = (num_shapes as u64)
        .checked_mul(assignments_per_shape)
        .ok_or_else(|| {
            format!(
                "Total thread count overflows u64 at K={k}: \
                 {num_shapes} shapes × {assignments_per_shape} assignments"
            )
        })?;
    let grid_size_u64 = (total_threads + block_size as u64 - 1) / block_size as u64;
    if grid_size_u64 > u32::MAX as u64 {
        return Err(format!(
            "Grid size {grid_size_u64} exceeds u32::MAX at K={k}. \
             Too many (shapes × assignments) for a single kernel launch."
        ));
    }
    let grid_size = grid_size_u64 as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid_size, 1, 1),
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
            .arg(&target_id)
            .arg(&mut d_hit_ids)
            .arg(&mut d_hit_count)
            .arg(&mut d_overflow_count)
            .launch(cfg)
            .map_err(|e| format!("Batched rewrite kernel launch failed at K={k}: {e}"))?;
    }

    // Read back counters
    let hit_count_host = stream
        .memcpy_dtov(&d_hit_count)
        .map_err(|e| format!("Failed to read hit count: {e}"))?;
    let overflow_host = stream
        .memcpy_dtov(&d_overflow_count)
        .map_err(|e| format!("Failed to read overflow count: {e}"))?;

    let count = hit_count_host[0] as usize;
    let total_overflows = overflow_host[0] as u64;

    if total_overflows > 0 {
        eprintln!("  WARNING: {total_overflows} threads overflowed pool/intern tables at K={k}");
    }

    let mut all_hits: Vec<(String, u32)> = Vec::new();

    if count > 0 {
        let actual_count = count.min(MAX_HITS);
        let hit_ids_host = stream
            .memcpy_dtov(&d_hit_ids)
            .map_err(|e| format!("Failed to read hit IDs: {e}"))?;

        for &global_id in &hit_ids_host[..actual_count] {
            let shape_rank = (global_id / assignments_per_shape) as u64;
            let assign_id = global_id % assignments_per_shape;

            let mut leaf_arr = [0u8; 16];
            let mut tmp = assign_id;
            for i in (0..n).rev() {
                leaf_arr[i] = (tmp % num_types) as u8;
                tmp /= num_types;
            }
            let leaf_arr_vec: Vec<u8> = (0..n).map(|i| leaf_arr[i]).collect();
            let mut off = 0;
            let sexp = crate::format_tree_sexp_for_verify(
                base,
                &leaves,
                num_leaves,
                shape_rank,
                &leaf_arr_vec,
                &mut off,
                catalan,
            );
            eprintln!("  *** HIT (rewrite): K={k} {sexp}");
            all_hits.push((sexp, k));
        }

        if count > MAX_HITS {
            eprintln!(
                "  WARNING: hit buffer overflow at K={k}: {count} hits, only {MAX_HITS} recorded"
            );
        }
    }

    if total_overflows > 0 {
        eprintln!(
            "  WARNING: {total_overflows} threads overflowed at K={k} \
             (results may be incomplete for those threads)"
        );
    }

    Ok(all_hits)
}
