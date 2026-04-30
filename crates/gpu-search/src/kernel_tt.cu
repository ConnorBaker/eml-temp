/**
 * TT search kernel: ternary T-basis target matching.
 *
 * Kept in its own translation unit so the runtime binary can load the
 * TT CUBIN only when `--base tt` is requested.
 */

#include "tt_search_basis.cuh"
#include "kernel_entrypoint_macros.cuh"
#include "rewrite_search_kernel.cuh"

GPU_SEARCH_DEFINE_SEARCH_KERNEL(
    search_kernel_tt_vars1_batched, TtSearchBasis, Vars1)
GPU_SEARCH_DEFINE_SEARCH_KERNEL(
    search_kernel_tt_vars2_batched, TtSearchBasis, Vars2)
