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
#include "kernel_entrypoint_macros.cuh"
#include "kernel_pilot_fingerprint.cuh"  // pool_subtree_hash + FNV constants
#include "kernel_frontier.cuh"

GPU_SEARCH_DEFINE_BINARY_FRONTIER_KERNEL(
    frontier_join_kernel_binary, EmlSearchBasis)
