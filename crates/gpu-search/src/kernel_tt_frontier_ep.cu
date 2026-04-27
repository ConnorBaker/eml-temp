/**
 * TT frontier join kernel: ternary layer-DP join for `tree-search
 * frontier --base tt`. This TU is separate from EML's frontier entry
 * so each CUBIN is fully specialized and runtime launch stays just a
 * direct kernel call with no basis dispatch.
 */

#include "tt_search_basis.cuh"
#include "kernel_pilot_fingerprint.cuh"  // pool_subtree_hash + FNV constants
#include "kernel_frontier.cuh"

extern "C" __global__ void frontier_join_kernel_tt_ternary(
    const uint8_t* __restrict__ witnesses_a,
    uint32_t       witness_len_a,
    uint32_t       num_a,
    const uint8_t* __restrict__ witnesses_b,
    uint32_t       witness_len_b,
    uint32_t       num_b,
    const uint8_t* __restrict__ witnesses_c,
    uint32_t       witness_len_c,
    uint32_t       num_c,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint8_t*       form_class_out,
    uint32_t*      overflow_count
) {
    frontier_join_kernel_ternary_impl<TtSearchBasis>(
        witnesses_a, witness_len_a, num_a,
        witnesses_b, witness_len_b, num_b,
        witnesses_c, witness_len_c, num_c,
        fingerprints_lo_out, fingerprints_hi_out,
        valid_out, form_class_out, overflow_count);
}
