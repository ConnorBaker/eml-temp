/**
 * Pilot fingerprint kernel: for the `tree-search pilot` diagnostic
 * and the `RawPilotResult` test-helper API. Emits per-thread
 * 128-bit structural fingerprints via dual-channel FNV-1a over the
 * canonicalized pool.
 *
 * Split off from the former combined `kernel_rewrite.cu` so the
 * 2 KiB-per-thread Fp128 hash array and its JIT cost are only paid
 * when the pilot is actually used.
 */

#include "eml_search_basis.cuh"
#include "kernel_pilot_fingerprint.cuh"

extern "C" __global__ void pilot_fingerprint_kernel_unary_batched(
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
    pilot_fingerprint_kernel_impl<EmlSearchBasis, SearchArity::UNARY>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape,
        fingerprints_lo_out, fingerprints_hi_out, valid_out, overflow_count);
}

extern "C" __global__ void pilot_fingerprint_kernel_binary_batched(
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
    pilot_fingerprint_kernel_impl<EmlSearchBasis, SearchArity::BINARY>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape,
        fingerprints_lo_out, fingerprints_hi_out, valid_out, overflow_count);
}
