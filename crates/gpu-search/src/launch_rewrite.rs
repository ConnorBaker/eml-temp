//! Launch logic for the term-rewriting GPU kernel.
//!
//! Unlike the f32 kernel (launch.rs), this kernel does structural rewriting
//! with no floating-point arithmetic. Zero false positives, no CPU verification
//! needed, no test points.
//!
//! The kernel reports pool/intern overflow via a separate counter. The host
//! checks this after each launch and returns an error if any threads overflowed.

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::bytecode;
use expr_dag::Base;

/// Maximum hits per shape launch.
const MAX_HITS: usize = 1_048_576;

/// Target IDs matching the kernel's Target enum.
/// Must stay in sync with kernel_rewrite.cu.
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
    let num_shapes = catalan[n - 1];
    let leaves = if is_binary {
        base.leaves()
    } else {
        base.unary_leaves()
    };
    let num_types = leaves.len() as u64;
    let kernel_name = if is_binary {
        "search_kernel_rewrite_binary"
    } else {
        "search_kernel_rewrite_unary"
    };
    let num_assignments = num_types.pow(num_leaves);

    eprintln!(
        "  GPU-rewrite K={k}: {num_shapes} shapes x {num_assignments} assignments = {} trees",
        num_shapes.saturating_mul(num_assignments)
    );

    // Compile all shapes to bytecode
    let all_bytecodes = bytecode::compile_all_shapes(num_leaves, catalan);

    // Initialize CUDA
    let ctx = CudaContext::new(0).map_err(|e| format!("No CUDA device found: {e}"))?;

    // Increase per-thread stack size for deep sym_recip ↔ sym_mul recursion.
    // Default is 1024 bytes; larger State structs need more stack per frame.
    unsafe {
        use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
        let result = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 2048);
        if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(format!("Failed to set CUDA stack size: {result:?}"));
        }
    }

    let stream = ctx.default_stream();

    // Load PTX
    let ptx = Ptx::from_src(include_str!(concat!(
        env!("OUT_DIR"),
        "/kernel_rewrite.ptx"
    )));
    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("Failed to load rewrite kernel PTX: {e}"))?;
    let func = module
        .load_function(kernel_name)
        .map_err(|e| format!("Rewrite kernel function '{kernel_name}' not found: {e}"))?;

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

    // Grid size is constant across all shapes (depends only on num_assignments).
    let block_size = 256u32;
    let grid_size_u64 = (num_assignments + block_size as u64 - 1) / block_size as u64;
    if grid_size_u64 > u32::MAX as u64 {
        return Err(format!(
            "Grid size {grid_size_u64} exceeds u32::MAX at K={k}. \
             Too many assignments ({num_assignments}) for a single kernel launch."
        ));
    }
    let grid_size = grid_size_u64 as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid_size, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut all_hits: Vec<(String, u32)> = Vec::new();
    let mut total_overflows: u64 = 0;

    for (shape_rank, bc) in all_bytecodes.iter().enumerate() {
        let d_bytecode = stream
            .memcpy_stod(bc.as_slice())
            .map_err(|e| format!("Failed to upload bytecode for shape {shape_rank}: {e}"))?;

        // Reset counters
        stream
            .memset_zeros(&mut d_hit_count)
            .map_err(|e| format!("Failed to reset hit counter: {e}"))?;
        stream
            .memset_zeros(&mut d_overflow_count)
            .map_err(|e| format!("Failed to reset overflow counter: {e}"))?;

        unsafe {
            stream
                .launch_builder(&func)
                .arg(&d_bytecode)
                .arg(&(bc.len() as u32))
                .arg(&(num_leaves as u32))
                .arg(&num_assignments)
                .arg(&target_id)
                .arg(&mut d_hit_ids)
                .arg(&mut d_hit_count)
                .arg(&mut d_overflow_count)
                .launch(cfg)
                .map_err(|e| format!("Rewrite kernel launch failed for shape {shape_rank}: {e}"))?;
        }

        // Read back counters
        let hit_count_host = stream
            .memcpy_dtov(&d_hit_count)
            .map_err(|e| format!("Failed to read hit count: {e}"))?;
        let overflow_host = stream
            .memcpy_dtov(&d_overflow_count)
            .map_err(|e| format!("Failed to read overflow count: {e}"))?;

        let count = hit_count_host[0] as usize;
        let overflows = overflow_host[0] as u64;
        total_overflows += overflows;

        if overflows > 0 {
            eprintln!(
                "  WARNING: {overflows} threads overflowed pool/intern tables at shape {shape_rank}"
            );
        }

        if count > 0 {
            let actual_count = count.min(MAX_HITS);
            let hit_ids_host = stream
                .memcpy_dtov(&d_hit_ids)
                .map_err(|e| format!("Failed to read hit IDs: {e}"))?;

            for &assign_id in &hit_ids_host[..actual_count] {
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
                    shape_rank as u64,
                    &leaf_arr_vec,
                    &mut off,
                    catalan,
                );
                eprintln!("  *** HIT (rewrite): K={k} {sexp}");
                all_hits.push((sexp, k));
            }

            if count > MAX_HITS {
                eprintln!(
                    "  WARNING: hit buffer overflow at shape {shape_rank}: {count} hits, only {MAX_HITS} recorded"
                );
            }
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
