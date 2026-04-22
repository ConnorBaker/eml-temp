/**
 * Frontier join kernel: for `tree-search frontier` and
 * `tree-search equiv-audit` which build R_k layer-by-layer. Takes
 * two witness bytecode arrays and emits per-pair 128-bit
 * fingerprints.
 *
 * Split off from the former combined `kernel_rewrite.cu` so cold
 * PTX JIT for the frontier kernel only fires when it's actually
 * used, not every time the search kernel runs.
 */

#include "eml_search_basis.cuh"
#include "kernel_pilot_fingerprint.cuh"  // pool_subtree_hash + FNV constants
#include "kernel_frontier.cuh"

extern "C" __global__ void frontier_join_kernel_binary(
    const uint8_t* __restrict__ witnesses_a,
    uint32_t       witness_len_a,
    uint32_t       num_a,
    const uint8_t* __restrict__ witnesses_b,
    uint32_t       witness_len_b,
    uint32_t       num_b,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint8_t*       form_class_out,
    uint32_t*      overflow_count
) {
    frontier_join_kernel_impl<EmlSearchBasis>(
        witnesses_a, witness_len_a, num_a,
        witnesses_b, witness_len_b, num_b,
        fingerprints_lo_out, fingerprints_hi_out,
        valid_out, form_class_out, overflow_count);
}
