#pragma once

// Thin extern "C" entrypoint generators for the per-basis CUDA translation
// units. The implementations remain fully template-specialized; these macros
// only keep the public kernel signatures from drifting across EML/TT wrappers.

#define GPU_SEARCH_DEFINE_SEARCH_KERNEL(NAME, BASIS, VARIANT)                    \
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
    search_kernel_batched_impl<BASIS, TargetVars::VARIANT>(                     \
        all_bytecodes, num_instrs, num_leaves, num_shapes,                       \
        assignments_per_shape, target_id,                                        \
        hit_global_ids, hit_count, overflow_count);                              \
}

#define GPU_SEARCH_DEFINE_PILOT_KERNEL(NAME, BASIS, VARIANT)                     \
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
    pilot_fingerprint_kernel_impl<BASIS, TargetVars::VARIANT>(                  \
        all_bytecodes, num_instrs, num_leaves, num_shapes,                       \
        assignments_per_shape,                                                   \
        fingerprints_lo_out, fingerprints_hi_out, valid_out, overflow_count);    \
}

#define GPU_SEARCH_DEFINE_BINARY_FRONTIER_KERNEL(NAME, BASIS)                    \
extern "C" __global__ void NAME(                                                \
    const uint8_t* __restrict__ witnesses_a,                                     \
    uint32_t       witness_len_a,                                                \
    uint32_t       num_a,                                                        \
    const uint8_t* __restrict__ witnesses_b,                                     \
    uint32_t       witness_len_b,                                                \
    uint32_t       num_b,                                                        \
    uint64_t*      fingerprints_lo_out,                                          \
    uint64_t*      fingerprints_hi_out,                                          \
    uint8_t*       valid_out,                                                    \
    uint8_t*       form_class_out,                                               \
    uint32_t*      overflow_count                                                \
) {                                                                             \
    frontier_join_kernel_binary_impl<BASIS>(                                     \
        witnesses_a, witness_len_a, num_a,                                       \
        witnesses_b, witness_len_b, num_b,                                       \
        fingerprints_lo_out, fingerprints_hi_out,                                \
        valid_out, form_class_out, overflow_count);                              \
}

#define GPU_SEARCH_DEFINE_TERNARY_FRONTIER_KERNEL(NAME, BASIS)                   \
extern "C" __global__ void NAME(                                                \
    const uint8_t* __restrict__ witnesses_a,                                     \
    uint32_t       witness_len_a,                                                \
    uint32_t       num_a,                                                        \
    const uint8_t* __restrict__ witnesses_b,                                     \
    uint32_t       witness_len_b,                                                \
    uint32_t       num_b,                                                        \
    const uint8_t* __restrict__ witnesses_c,                                     \
    uint32_t       witness_len_c,                                                \
    uint32_t       num_c,                                                        \
    uint64_t*      fingerprints_lo_out,                                          \
    uint64_t*      fingerprints_hi_out,                                          \
    uint8_t*       valid_out,                                                    \
    uint8_t*       form_class_out,                                               \
    uint32_t*      overflow_count                                                \
) {                                                                             \
    frontier_join_kernel_ternary_impl<BASIS>(                                    \
        witnesses_a, witness_len_a, num_a,                                       \
        witnesses_b, witness_len_b, num_b,                                       \
        witnesses_c, witness_len_c, num_c,                                       \
        fingerprints_lo_out, fingerprints_hi_out,                                \
        valid_out, form_class_out, overflow_count);                              \
}
