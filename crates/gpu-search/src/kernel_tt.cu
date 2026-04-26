/**
 * TT search kernel: ternary T-basis target matching.
 *
 * Kept in its own translation unit so the runtime binary can load the
 * TT CUBIN only when `--base tt` is requested.
 */

#include "tt_search_basis.cuh"
#include "rewrite_search_kernel.cuh"

extern "C" __global__ void search_kernel_tt_unary_batched(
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
    search_kernel_batched_impl<TtSearchBasis, SearchArity::UNARY>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape, target_id,
        hit_global_ids, hit_count, overflow_count);
}

extern "C" __global__ void search_kernel_tt_binary_batched(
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
    search_kernel_batched_impl<TtSearchBasis, SearchArity::BINARY>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape, target_id,
        hit_global_ids, hit_count, overflow_count);
}
