/**
 * TT pilot fingerprint kernel. Kept in a separate translation unit
 * from the EML pilot so EML runtime module load and first-use cost do
 * not include TT's ternary rewrite instantiations.
 */

#include "tt_search_basis.cuh"
#include "kernel_pilot_fingerprint.cuh"

extern "C" __global__ void pilot_fingerprint_kernel_tt_unary_batched(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint32_t*      overflow_count
) {
    pilot_fingerprint_kernel_impl<TtSearchBasis, TargetVars::Vars1>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape,
        fingerprints_lo_out, fingerprints_hi_out, valid_out, overflow_count);
}

extern "C" __global__ void pilot_fingerprint_kernel_tt_binary_batched(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint32_t*      overflow_count
) {
    pilot_fingerprint_kernel_impl<TtSearchBasis, TargetVars::Vars2>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape,
        fingerprints_lo_out, fingerprints_hi_out, valid_out, overflow_count);
}

extern "C" __global__ void pilot_fingerprint_kernel_tt_vars3_batched(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint32_t*      overflow_count
) {
    pilot_fingerprint_kernel_impl<TtSearchBasis, TargetVars::Vars3>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape,
        fingerprints_lo_out, fingerprints_hi_out, valid_out, overflow_count);
}
