#pragma once

// Frontier-DP join kernel: given two arrays of witness bytecodes R_a
// and R_b, with fixed per-witness stride, evaluate
//   combine(R_a[i], R_b[j])
// for every pair (i, j), and emit the structural fingerprint of the
// resulting canonical form.
//
// The witness bytecode encoding differs from the Catalan-enumeration
// search kernel: here a bytecode byte < 128 is a *leaf kind index*
// (0=One, 1=Var0, 2=Var1, 3=NegInf) rather than a leaf *position* in
// a position→kind assignment vector. This makes witnesses fully
// self-contained: the bytecode alone reconstructs the tree.
//
// Output has two parallel buffers:
//   * `fingerprints_out[tid]` — the structural hash.
//   * `valid_out[tid]`        — 1 if the hash is meaningful; 0 if the
//                                thread produced Undef or overflowed.
// Separate-valid replaces the previous magic-sentinel scheme (fp==0
// meant "invalid"), which silently dropped any valid form whose hash
// happened to be 0. The extra u8 per thread costs N bytes output vs
// the u64 fingerprint's 8N bytes — +12.5% output memory, zero
// collision risk.

#include "rewrite_kernel_config.cuh"
#include "kernel_pilot_fingerprint.cuh"  // pool_subtree_hash
#include "syntax/eml/expr.cuh"
#include "eml_search_basis.cuh"

namespace backend::gpu {

// Map a witness leaf-kind byte to the kernel's Expr handle for that
// leaf. Must stay in sync with the host-side LeafKind encoding and
// EmlSearchBasis::leaf_expr. The mapping is a small compile-time
// switch rather than a `type_nodes[]` array because the witness
// bytecode hardcodes the kind, so we don't need per-thread indirection.
__forceinline__ __device__
syntax::eml::Expr witness_leaf_expr(uint8_t kind) {
    // Matches EmlSearchBasis::Leaf: ONE=0, VAR0=1, VAR1=2, NEGINF=3.
    switch (kind) {
        case 0: return theory::eml::EXPR_RAT_ONE;
        case 1: return theory::eml::EXPR_VAR0;
        case 2: return theory::eml::EXPR_VAR1;
        case 3: return theory::eml::EXPR_NEGINF;
        default: return theory::eml::EXPR_UNDEF;  // poisoned, invalid kind
    }
}

}  // namespace backend::gpu

// One thread = one (i, j) pair. Stride layout keeps memory access
// coalesced within a warp when num_b is large and contiguous across
// threads: tid → (i = tid / num_b, j = tid % num_b).

template <class Basis>
__device__ void frontier_join_kernel_impl(
    const uint8_t* __restrict__ witnesses_a,
    uint32_t       witness_len_a,
    uint32_t       num_a,
    const uint8_t* __restrict__ witnesses_b,
    uint32_t       witness_len_b,
    uint32_t       num_b,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint32_t*      overflow_count
) {
    using Runtime = typename Basis::runtime;
    using State = typename Runtime::state_type;
    using Expr  = typename Runtime::expr_type;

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

    for (uint32_t p = 0; p < witness_len_a; p++) {
        uint8_t op = __ldg(&a_bytes[p]);
        if (op < 128) {
            stack[sp++] = backend::gpu::witness_leaf_expr(op);
        } else {
            Expr right = stack[--sp];
            Expr left  = stack[--sp];
            Expr result = Basis::combine(&state, left, right);
            stack[sp++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] {
                goto degenerate;
            }
        }
    }
    for (uint32_t p = 0; p < witness_len_b; p++) {
        uint8_t op = __ldg(&b_bytes[p]);
        if (op < 128) {
            stack[sp++] = backend::gpu::witness_leaf_expr(op);
        } else {
            Expr right = stack[--sp];
            Expr left  = stack[--sp];
            Expr result = Basis::combine(&state, left, right);
            stack[sp++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] {
                goto degenerate;
            }
        }
    }
    // Final combine: stack now has (A_result, B_result), combine them.
    {
        Expr right = stack[--sp];
        Expr left  = stack[--sp];
        Expr result = Basis::combine(&state, left, right);
        stack[sp++] = result;
    }

    if (Runtime::overflowed(state)) [[unlikely]] {
        atomicAdd(overflow_count, 1);
        fingerprints_lo_out[tid] = 0;
        fingerprints_hi_out[tid] = 0;
        valid_out[tid] = 0;
        return;
    }
    if (Runtime::is_undef(stack[0])) {
        fingerprints_lo_out[tid] = 0;
        fingerprints_hi_out[tid] = 0;
        valid_out[tid] = 0;
        return;
    }

    {
        backend::gpu::Fp128 fp =
            backend::gpu::pool_subtree_hash(state.pool, state.pool_size, stack[0]);
        fingerprints_lo_out[tid] = fp.lo;
        fingerprints_hi_out[tid] = fp.hi;
        valid_out[tid] = 1;
    }
    return;

degenerate:
    // A sub-evaluation reduced to Undef before the final combine; the
    // pair contributes no valid fingerprint.
    if (Runtime::overflowed(state)) atomicAdd(overflow_count, 1);
    fingerprints_lo_out[tid] = 0;
    fingerprints_hi_out[tid] = 0;
    valid_out[tid] = 0;
}
