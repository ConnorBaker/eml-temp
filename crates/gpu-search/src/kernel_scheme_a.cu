/**
 * Scheme A frontier join kernel — 64-bit single-channel fingerprint.
 *
 * Mirrors the generated EML frontier entrypoint but emits only a single u64
 * fingerprint per pair (no hi channel). The per-thread hash accumulator
 * shrinks from 2 KiB to 1 KiB as a direct consequence, which is the
 * primary kernel-side win (see `docs/research/smaller_fingerprints.md`
 * §2A for the full cost-model discussion — halved local memory, halved
 * output-buffer bandwidth, recovered pilot compute throughput).
 *
 * Host-side collision handling lives in the Rust `scheme_a::recheck`
 * module; this TU is pure hash emission.
 *
 * Only compiled when the `scheme-a` cargo feature (and thus the
 * `-DSCHEME_A` preprocessor define) is active; see `build.rs`.
 */

#include "generated_search_basis_eml.cuh"
#include "kernel_frontier.cuh"           // classify_form + FORM_CLASS_* constants
#include "kernel_pilot_fingerprint.cuh"  // pool_subtree_hash_fp64 + FNV constants
#include "rewrite_kernel_config.cuh"
#include "syntax/eml/expr.cuh"

#ifndef SCHEME_A
#error "kernel_scheme_a.cu must be compiled with -DSCHEME_A; see build.rs"
#endif

// One thread = one (i, j) pair. Signature mirrors the 128-bit
// frontier kernel except the `fingerprints_hi_out` buffer is gone.
//
// The entry-point name is deliberately distinct (`_scheme_a` suffix) so
// a single PTX file can safely coexist with the default frontier PTX
// in the same cudarc module cache — each launcher asks for its named
// function explicitly.
extern "C" __global__ void frontier_join_kernel_binary_scheme_a(
    const uint8_t* __restrict__ witnesses_a,
    uint32_t       witness_len_a,
    uint32_t       num_a,
    const uint8_t* __restrict__ witnesses_b,
    uint32_t       witness_len_b,
    uint32_t       num_b,
    uint64_t*      fingerprints_out,
    uint8_t*       valid_out,
    uint8_t*       form_class_out,
    uint32_t*      overflow_count
) {
    using Basis   = EmlSearchBasis;
    using Runtime = typename Basis::runtime;
    using State   = typename Runtime::state_type;
    using Expr    = typename Runtime::expr_type;

    static_assert(Basis::ARITY == 2,
        "frontier_join_kernel_binary_scheme_a assumes a binary basis; "
        "higher-arity bases require a separate N-join kernel.");

    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(num_a) * num_b;
    if (tid >= total) return;

    uint32_t i = static_cast<uint32_t>(tid / num_b);
    uint32_t j = static_cast<uint32_t>(tid % num_b);

    const uint8_t* a_bytes = &witnesses_a[static_cast<size_t>(i) * witness_len_a];
    const uint8_t* b_bytes = &witnesses_b[static_cast<size_t>(j) * witness_len_b];

    State state;
    Runtime::init(&state);

    Expr stack[MAX_LEAVES + 1];
    int sp = 0;

    constexpr int K_ARITY = Basis::ARITY;
    for (uint32_t p = 0; p < witness_len_a; p++) {
        uint8_t op = __ldg(&a_bytes[p]);
        if (op < 128) {
            stack[sp++] = backend::gpu::BasisTraits<typename Basis::tag>::witness_leaf_expr(op);
        } else {
            Expr children[K_ARITY];
            #pragma unroll
            for (int k = K_ARITY - 1; k >= 0; k--) children[k] = stack[--sp];
            Expr result = Basis::combine(&state, children);
            stack[sp++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] { goto degenerate; }
        }
    }
    for (uint32_t p = 0; p < witness_len_b; p++) {
        uint8_t op = __ldg(&b_bytes[p]);
        if (op < 128) {
            stack[sp++] = backend::gpu::BasisTraits<typename Basis::tag>::witness_leaf_expr(op);
        } else {
            Expr children[K_ARITY];
            #pragma unroll
            for (int k = K_ARITY - 1; k >= 0; k--) children[k] = stack[--sp];
            Expr result = Basis::combine(&state, children);
            stack[sp++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] { goto degenerate; }
        }
    }
    {
        Expr children[K_ARITY];
        #pragma unroll
        for (int k = K_ARITY - 1; k >= 0; k--) children[k] = stack[--sp];
        Expr result = Basis::combine(&state, children);
        stack[sp++] = result;
    }

    if (Runtime::overflowed(state)) [[unlikely]] {
        atomicAdd(overflow_count, 1);
        fingerprints_out[tid] = 0;
        valid_out[tid] = 0;
        if (form_class_out) form_class_out[tid] = FORM_CLASS_COMPOUND;
        return;
    }
    if (Runtime::is_undef(stack[0])) {
        fingerprints_out[tid] = 0;
        valid_out[tid] = 0;
        if (form_class_out) form_class_out[tid] = FORM_CLASS_COMPOUND;
        return;
    }

    fingerprints_out[tid] =
        backend::gpu::pool_subtree_hash_fp64<typename Basis::tag>(
            state.pool, state.pool_size, stack[0]);
    valid_out[tid] = 1;
    if (form_class_out) {
        form_class_out[tid] = classify_form<typename Basis::tag>(&state, stack[0]);
    }
    return;

degenerate:
    if (Runtime::overflowed(state)) atomicAdd(overflow_count, 1);
    fingerprints_out[tid] = 0;
    valid_out[tid] = 0;
    if (form_class_out) form_class_out[tid] = FORM_CLASS_COMPOUND;
}
