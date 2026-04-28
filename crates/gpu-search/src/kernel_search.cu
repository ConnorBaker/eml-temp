/**
 * search kernel: Fuss-Catalan-enumeration target matching. Baseline
 * path for `tree-search search` — no fingerprints, just
 * stack[0] == target_root equality.
 *
 * Split off from the former combined `kernel_rewrite.cu` so cold
 * PTX JIT for this kernel doesn't pay the cost of the pilot and
 * frontier kernels (whose Fp128 hash arrays have significant local
 * memory pressure).
 */

#include "eml_search_basis.cuh"
#include "rewrite_search_kernel.cuh"

extern "C" __global__ void search_kernel_rewrite_vars1_batched(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint32_t       target_id,
    uint64_t*      hit_global_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    search_kernel_batched_impl<EmlSearchBasis, TargetVars::Vars1>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape, target_id,
        hit_global_ids, hit_count, overflow_count);
}

extern "C" __global__ void search_kernel_rewrite_vars2_batched(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint32_t       target_id,
    uint64_t*      hit_global_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    search_kernel_batched_impl<EmlSearchBasis, TargetVars::Vars2>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape, target_id,
        hit_global_ids, hit_count, overflow_count);
}
