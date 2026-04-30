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
#include "kernel_entrypoint_macros.cuh"
#include "rewrite_search_kernel.cuh"

GPU_SEARCH_DEFINE_SEARCH_KERNEL(
    search_kernel_rewrite_vars1_batched, EmlSearchBasis, Vars1)
GPU_SEARCH_DEFINE_SEARCH_KERNEL(
    search_kernel_rewrite_vars2_batched, EmlSearchBasis, Vars2)
