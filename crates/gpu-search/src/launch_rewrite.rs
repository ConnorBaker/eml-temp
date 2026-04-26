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

use crate::bytecode;
use crate::module_image::{SEARCH, TT_SEARCH, load_kernel_module};
use expr_dag::Base;

mod kernel_config {
    include!(concat!(env!("OUT_DIR"), "/kernel_config.rs"));
}

/// Target IDs matching the search-basis target order in
/// `src/{eml,tt}_search_basis.cuh`. `build.rs` checks those device-side
/// tuples against the generated manifest used here.
fn target_name_to_id(name: &str) -> Option<u32> {
    kernel_config::SEARCH_TARGET_NAMES
        .iter()
        .position(|candidate| *candidate == name)
        .map(|id| id as u32)
}

pub fn gpu_search_rewrite_supported_targets() -> &'static [&'static str] {
    kernel_config::SEARCH_TARGET_NAMES
}

pub fn gpu_search_rewrite_supports_target(name: &str) -> bool {
    target_name_to_id(name).is_some()
}

fn search_kernel_for(
    base: &dyn Base,
    is_binary_target: bool,
) -> Result<(&'static crate::module_image::KernelModuleSpec, &'static str), String> {
    match (base.name(), is_binary_target) {
        ("eml", false) => Ok((&SEARCH, crate::kernels::SEARCH_UNARY)),
        ("eml", true) => Ok((&SEARCH, crate::kernels::SEARCH_BINARY)),
        ("tt", false) => Ok((&TT_SEARCH, crate::kernels::TT_SEARCH_UNARY)),
        ("tt", true) => Ok((&TT_SEARCH, crate::kernels::TT_SEARCH_BINARY)),
        (name, _) => Err(format!(
            "GPU rewrite search has no kernel image for base '{name}'. \
             Supported GPU bases: eml, tt."
        )),
    }
}

fn k_to_internal_and_leaves(k: u32, arity: usize) -> Result<(usize, u32), String> {
    if arity < 2 {
        return Err(format!("base arity must be at least 2, got {arity}"));
    }
    if k < 1 {
        return Err(format!("K must be at least 1, got K={k}"));
    }
    let arity_u32 = arity as u32;
    let rest = k - 1;
    if rest % arity_u32 != 0 {
        return Err(format!(
            "K={k} is not a valid total node count for arity-{arity} trees; \
             valid K satisfy K = {arity}*n + 1."
        ));
    }
    let num_internal = (rest / arity_u32) as usize;
    let num_leaves = ((arity - 1) * num_internal + 1) as u32;
    Ok((num_internal, num_leaves))
}

fn format_tree_sexp_from_bytecode(
    base: &dyn Base,
    leaves: &[expr_dag::Leaf],
    bytecode: &[u8],
    leaf_code: &[u8],
) -> Result<String, String> {
    let arity = base.arity();
    let tag = base.sexp_tag();
    let mut stack: Vec<String> = Vec::with_capacity(bytecode.len());
    for &op in bytecode {
        if op != bytecode::OP_APPLY {
            let leaf_pos = op as usize;
            let leaf_kind = *leaf_code.get(leaf_pos).ok_or_else(|| {
                format!("bytecode leaf index {leaf_pos} exceeds leaf assignment length")
            })? as usize;
            let leaf = leaves
                .get(leaf_kind)
                .ok_or_else(|| format!("leaf kind {leaf_kind} exceeds leaf alphabet length"))?;
            stack.push(leaf.sexp.to_string());
            continue;
        }

        if stack.len() < arity {
            return Err(format!(
                "malformed bytecode for base '{}': apply needs {arity} operands, stack has {}",
                base.name(),
                stack.len()
            ));
        }
        let children = stack.split_off(stack.len() - arity);
        stack.push(format!("({tag} {})", children.join(" ")));
    }
    match stack.len() {
        1 => Ok(stack.pop().unwrap()),
        n => Err(format!(
            "malformed bytecode for base '{}': final stack has {n} entries",
            base.name()
        )),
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
    shape_counts: &[u64],
) -> Result<Vec<(String, u32)>, String> {
    let target_id = target_name_to_id(target_name)
        .ok_or_else(|| format!("Target '{target_name}' not supported by rewrite kernel"))?;

    let arity = base.arity();
    let (num_internal, num_leaves) = k_to_internal_and_leaves(k, arity)?;
    if num_leaves > kernel_config::MAX_LEAVES {
        return Err(format!(
            "K={k} has {num_leaves} leaves for base '{}', exceeding the rewrite kernel's \
             MAX_LEAVES={}. Increase MAX_LEAVES in rewrite_kernel_config.cuh and rebuild.",
            base.name(),
            kernel_config::MAX_LEAVES
        ));
    }
    let n = num_leaves as usize;
    let num_shapes_u64 = *shape_counts.get(num_internal).ok_or_else(|| {
        format!(
            "shape-count table too short for base '{}' at K={k}: \
             need index {num_internal}",
            base.name()
        )
    })?;
    if num_shapes_u64 > u32::MAX as u64 {
        return Err(format!(
            "Number of shapes ({num_shapes_u64}) exceeds u32::MAX at K={k}. \
             Fuss-Catalan number too large for GPU kernel parameter."
        ));
    }
    let num_shapes = num_shapes_u64 as u32;
    let leaves = if is_binary {
        base.leaves()
    } else {
        base.unary_leaves()
    };
    let num_types = leaves.len() as u64;
    let (module_spec, kernel_name) = search_kernel_for(base, is_binary)?;
    let assignments_per_shape = num_types
        .checked_pow(num_leaves)
        .ok_or_else(|| format!("assignments_per_shape overflows u64 at K={k}"))?;

    eprintln!(
        "  GPU-rewrite base={} K={k}: {num_shapes} shapes x {assignments_per_shape} assignments = {} trees",
        base.name(),
        (num_shapes as u64).saturating_mul(assignments_per_shape)
    );

    // Compile all shapes to bytecode and pack contiguously
    let all_bytecodes = bytecode::compile_all_shapes(arity, num_leaves, shape_counts);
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

    let module = load_kernel_module(&ctx, module_spec)?;
    let func = module
        .load_function(kernel_name)
        .map_err(|e| format!("Rewrite kernel function '{kernel_name}' not found: {e}"))?;

    // Upload packed bytecodes
    let d_bytecodes = stream
        .memcpy_stod(&packed_bytecodes)
        .map_err(|e| format!("Failed to upload packed bytecodes: {e}"))?;

    // Allocate output buffers
    let mut d_hit_ids: CudaSlice<u64> = stream
        .alloc_zeros(kernel_config::MAX_HITS)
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
        return Err(format!(
            "{total_overflows} threads overflowed pool/intern tables at K={k}; \
             rewrite search results would be incomplete"
        ));
    }
    if count > kernel_config::MAX_HITS {
        return Err(format!(
            "hit buffer overflow at K={k}: kernel recorded {count} hits but host buffer holds \
             only {}; rewrite search results would be incomplete",
            kernel_config::MAX_HITS
        ));
    }

    let mut all_hits: Vec<(String, u32)> = Vec::new();

    if count > 0 {
        let hit_ids_host = stream
            .memcpy_dtov(&d_hit_ids)
            .map_err(|e| format!("Failed to read hit IDs: {e}"))?;

        for &global_id in &hit_ids_host[..count] {
            let shape_rank = (global_id / assignments_per_shape) as u64;
            let assign_id = global_id % assignments_per_shape;

            let mut leaf_arr = vec![0u8; n];
            let mut tmp = assign_id;
            for i in (0..n).rev() {
                leaf_arr[i] = (tmp % num_types) as u8;
                tmp /= num_types;
            }
            let sexp = format_tree_sexp_from_bytecode(
                base,
                &leaves,
                &all_bytecodes[shape_rank as usize],
                &leaf_arr,
            )?;
            eprintln!("  *** HIT (rewrite): K={k} {sexp}");
            all_hits.push((sexp, k));
        }
    }

    Ok(all_hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_target_ids_match_generated_manifest() {
        let expected = [
            ("exp", 0),
            ("ln", 1),
            ("neg", 2),
            ("recip", 3),
            ("sub", 4),
            ("add", 5),
            ("mul", 6),
            ("div", 7),
            ("sqr", 8),
        ];
        assert_eq!(kernel_config::SEARCH_TARGET_NAMES.len(), expected.len());
        for (name, id) in expected {
            assert_eq!(target_name_to_id(name), Some(id));
        }
        assert_eq!(target_name_to_id("sqrt"), None);
    }

    #[test]
    fn k_to_internal_and_leaves_handles_ternary_tt_sizes() {
        assert_eq!(k_to_internal_and_leaves(1, 3), Ok((0, 1)));
        assert_eq!(k_to_internal_and_leaves(4, 3), Ok((1, 3)));
        assert_eq!(k_to_internal_and_leaves(7, 3), Ok((2, 5)));
        assert!(k_to_internal_and_leaves(2, 3).is_err());
        assert!(k_to_internal_and_leaves(3, 3).is_err());
        assert!(k_to_internal_and_leaves(5, 3).is_err());
    }
}
