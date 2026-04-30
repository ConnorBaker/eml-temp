/**
 * TT pilot fingerprint kernel. Kept in a separate translation unit
 * from the EML pilot so EML runtime module load and first-use cost do
 * not include TT's ternary rewrite instantiations.
 */

#include "tt_search_basis.cuh"
#include "kernel_entrypoint_macros.cuh"
#include "kernel_pilot_fingerprint.cuh"

GPU_SEARCH_DEFINE_PILOT_KERNEL(
    pilot_fingerprint_kernel_tt_vars1_batched, TtSearchBasis, Vars1)
GPU_SEARCH_DEFINE_PILOT_KERNEL(
    pilot_fingerprint_kernel_tt_vars2_batched, TtSearchBasis, Vars2)
GPU_SEARCH_DEFINE_PILOT_KERNEL(
    pilot_fingerprint_kernel_tt_vars3_batched, TtSearchBasis, Vars3)
