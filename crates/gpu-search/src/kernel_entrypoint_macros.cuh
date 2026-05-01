#pragma once

// Thin extern "C" entrypoint generators for the per-basis CUDA translation
// units. The implementations remain fully template-specialized; these macros
// only keep the public kernel signatures from drifting across EML/TT wrappers.

#define GPU_SEARCH_DEFINE_SEARCH_KERNEL(NAME, BASIS, TARGET_VARS)                \
extern "C" __global__ void NAME(                                                \
    const uint8_t* __restrict__ all_bytecodes,                                   \
    uint32_t       num_instrs,                                                   \
    uint32_t       num_leaves,                                                   \
    uint32_t       num_shapes,                                                   \
    uint64_t       assignments_per_shape,                                        \
    uint32_t       target_id,                                                    \
    uint64_t*      hit_global_ids,                                               \
    uint32_t*      hit_count,                                                    \
    uint32_t*      overflow_count                                                \
) {                                                                             \
    search_kernel_batched_impl<BASIS, TARGET_VARS>(                             \
        all_bytecodes, num_instrs, num_leaves, num_shapes,                       \
        assignments_per_shape, target_id,                                        \
        hit_global_ids, hit_count, overflow_count);                              \
}

#define GPU_SEARCH_DEFINE_PILOT_KERNEL(NAME, BASIS, TARGET_VARS)                 \
extern "C" __global__ void NAME(                                                \
    const uint8_t* __restrict__ all_bytecodes,                                   \
    uint32_t       num_instrs,                                                   \
    uint32_t       num_leaves,                                                   \
    uint32_t       num_shapes,                                                   \
    uint64_t       assignments_per_shape,                                        \
    uint64_t*      fingerprints_lo_out,                                          \
    uint64_t*      fingerprints_hi_out,                                          \
    uint8_t*       valid_out,                                                    \
    uint32_t*      overflow_count                                                \
) {                                                                             \
    pilot_fingerprint_kernel_impl<BASIS, TARGET_VARS>(                          \
        all_bytecodes, num_instrs, num_leaves, num_shapes,                       \
        assignments_per_shape,                                                   \
        fingerprints_lo_out, fingerprints_hi_out, valid_out, overflow_count);    \
}
