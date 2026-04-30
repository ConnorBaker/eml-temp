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
#include "kernel_entrypoint_macros.cuh"
#include "kernel_pilot_fingerprint.cuh"

GPU_SEARCH_DEFINE_PILOT_KERNEL(
    pilot_fingerprint_kernel_vars1_batched, EmlSearchBasis, Vars1)
GPU_SEARCH_DEFINE_PILOT_KERNEL(
    pilot_fingerprint_kernel_vars2_batched, EmlSearchBasis, Vars2)
