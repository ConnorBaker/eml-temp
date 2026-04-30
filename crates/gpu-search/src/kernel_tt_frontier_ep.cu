/**
 * TT frontier join kernel: ternary layer-DP join for `tree-search
 * frontier --base tt`. This TU is separate from EML's frontier entry
 * so each CUBIN is fully specialized and runtime launch stays just a
 * direct kernel call with no basis dispatch.
 */

#include "tt_search_basis.cuh"
#include "kernel_entrypoint_macros.cuh"
#include "kernel_pilot_fingerprint.cuh"  // pool_subtree_hash + FNV constants
#include "kernel_frontier.cuh"

GPU_SEARCH_DEFINE_TERNARY_FRONTIER_KERNEL(
    frontier_join_kernel_tt_ternary, TtSearchBasis)
