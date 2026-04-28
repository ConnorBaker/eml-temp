#pragma once

// Frontier-DP join kernels: given N arrays of witness bytecodes with
// fixed per-witness stride, evaluate
//   combine(R_0[i0], ..., R_{N-1}[iN])
// for every ordered tuple and emit the structural fingerprint of the
// resulting canonical form.
//
// The witness bytecode encoding differs from the Catalan-enumeration
// search kernel: here a bytecode byte < 128 is a *leaf kind index*
// a basis-local leaf kind index rather than a leaf *position* in a
// position->kind assignment vector. This makes witnesses fully
// self-contained: the bytecode alone reconstructs the tree. The leaf
// byte alphabet is basis-specific and flows through BasisTraits.
//
// Output has three parallel buffers:
//   * `fingerprints_out[tid]` — the structural hash.
//   * `valid_out[tid]`        — 1 if the hash is meaningful; 0 if the
//                                thread produced Undef or overflowed.
//   * `form_class_out[tid]`   — six-bucket classification of the root
//                                form (compound / pos-rat / zero /
//                                neg-rat / NegInf / PosInf); meaningful
//                                only when valid == 1.
// Separate-valid replaces the previous magic-sentinel scheme (fp==0
// meant "invalid"), which silently dropped any valid form whose hash
// happened to be 0. The extra u8 per thread costs N bytes output vs
// the u64 fingerprint's 8N bytes — +12.5% output memory, zero
// collision risk. The form_class byte adds another N bytes; it feeds
// Implementation-0 histograms (GPU_SEARCH_HISTOGRAM_FILE) and the
// Implementation-3 child-position Undef annotation used to pre-filter
// joins at future layers.

#include "rewrite_kernel_config.cuh"
#include "kernel_pilot_fingerprint.cuh"  // pool_subtree_hash
#include "backend/gpu/basis_traits.cuh"

// ---------- form-class byte ----------
//
// Six-bucket classification of a retained frontier form's root. The
// classification is cheap to compute on GPU (a single switch on the
// disc byte + one pool read for the Rat case) and is the single source
// of truth consumed by:
//   * the Implementation-0 histogram emitter (GPU_SEARCH_HISTOGRAM_FILE)
//     which logs per-layer counts of each bucket,
//   * the Implementation-3 `BasisFrontierHooks::is_undef_as_child_at`
//     trait which pre-filters join tuples where a child witness would
//     produce Undef under the basis combine (e.g., `ln(NegInf)`).
//
// Keep these constants in lockstep with the Rust-side enum in
// `launch_frontier.rs`. Drift would silently corrupt the histogram and
// the filter; `tests/frontier_form_class.rs` (not yet shipping) is the
// intended guard.
#define FORM_CLASS_COMPOUND 0  // root kind is a compound Op
#define FORM_CLASS_POS_RAT  1  // Rat with numerator > 0
#define FORM_CLASS_ZERO     2  // Rat with numerator = 0
#define FORM_CLASS_NEG_RAT  3  // Rat with numerator < 0
#define FORM_CLASS_NEGINF   4
#define FORM_CLASS_POSINF   5

// Generic form classifier. Per-basis behavior flows through
// `BasisTraits<Tag>::{rat_kind, neg_inf_kind, pos_inf_kind, rat_value}`
// so the function works for any basis that satisfies the basis-traits
// contract (EML and TT both do).
template <class Tag>
[[nodiscard]] __forceinline__ __device__
uint8_t classify_form(typename backend::gpu::BasisTraits<Tag>::state* s,
                      typename backend::gpu::BasisTraits<Tag>::expr root) {
    using Traits = backend::gpu::BasisTraits<Tag>;
    using Kinds  = typename Traits::kinds;
    const uint8_t d = root.disc();
    if (d == syntax::KindTraitsFor<Kinds, typename Traits::neg_inf_kind>::disc)
        return FORM_CLASS_NEGINF;
    if (d == syntax::KindTraitsFor<Kinds, typename Traits::pos_inf_kind>::disc)
        return FORM_CLASS_POSINF;
    if (d == syntax::KindTraitsFor<Kinds, typename Traits::rat_kind>::disc) {
        const int v = Traits::rat_value(s, root);
        if (v == 0) return FORM_CLASS_ZERO;
        return (v > 0) ? FORM_CLASS_POS_RAT : FORM_CLASS_NEG_RAT;
    }
    return FORM_CLASS_COMPOUND;
}

template <class Basis>
[[nodiscard]] __forceinline__ __device__
bool frontier_eval_witness(
    const uint8_t* __restrict__ bytes,
    uint32_t       witness_len,
    typename Basis::runtime::state_type* state,
    typename Basis::runtime::expr_type*  stack,
    int*           sp
) {
    using Runtime = typename Basis::runtime;
    using Expr = typename Runtime::expr_type;
    constexpr int K_ARITY = Basis::ARITY;

    for (uint32_t p = 0; p < witness_len; p++) {
        uint8_t op = __ldg(&bytes[p]);
        if (op < 128) {
            stack[(*sp)++] =
                backend::gpu::BasisTraits<typename Basis::tag>::witness_leaf_expr(op);
        } else {
            Expr children[K_ARITY];
            #pragma unroll
            for (int k = K_ARITY - 1; k >= 0; k--) children[k] = stack[--(*sp)];
            Expr result = Basis::combine(state, children);
            stack[(*sp)++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] {
                return false;
            }
        }
    }
    return true;
}

__forceinline__ __device__
void frontier_emit_invalid(
    uint64_t       tid,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint8_t*       form_class_out
) {
    fingerprints_lo_out[tid] = 0;
    fingerprints_hi_out[tid] = 0;
    valid_out[tid] = 0;
    if (form_class_out) form_class_out[tid] = FORM_CLASS_COMPOUND;
}

template <class Basis>
__forceinline__ __device__
void frontier_emit_result(
    uint64_t       tid,
    typename Basis::runtime::state_type& state,
    typename Basis::runtime::expr_type   root,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint8_t*       form_class_out,
    uint32_t*      overflow_count
) {
    using Runtime = typename Basis::runtime;
    if (Runtime::overflowed(state)) [[unlikely]] {
        atomicAdd(overflow_count, 1);
        frontier_emit_invalid(tid, fingerprints_lo_out, fingerprints_hi_out,
                              valid_out, form_class_out);
        return;
    }
    if (Runtime::is_undef(root)) {
        frontier_emit_invalid(tid, fingerprints_lo_out, fingerprints_hi_out,
                              valid_out, form_class_out);
        return;
    }

    backend::gpu::Fp128 fp =
        backend::gpu::pool_subtree_hash<typename Basis::tag>(
            state.pool, state.pool_size, root);
    fingerprints_lo_out[tid] = fp.lo;
    fingerprints_hi_out[tid] = fp.hi;
    valid_out[tid] = 1;
    if (form_class_out) {
        form_class_out[tid] =
            classify_form<typename Basis::tag>(&state, root);
    }
}

// One thread = one (i, j) pair. Stride layout keeps memory access
// coalesced within a warp when num_b is large and contiguous across
// threads: tid -> (i = tid / num_b, j = tid % num_b).
template <class Basis>
__device__ void frontier_join_kernel_binary_impl(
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
    using Runtime = typename Basis::runtime;
    using State = typename Runtime::state_type;
    using Expr  = typename Runtime::expr_type;

    static_assert(Basis::ARITY == 2,
        "frontier_join_kernel_binary_impl requires Basis::ARITY == 2");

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
            stack[sp++] =
                backend::gpu::BasisTraits<typename Basis::tag>::witness_leaf_expr(op);
        } else {
            Expr children[K_ARITY];
            #pragma unroll
            for (int k = K_ARITY - 1; k >= 0; k--) children[k] = stack[--sp];
            Expr result = Basis::combine(&state, children);
            stack[sp++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] goto degenerate;
        }
    }
    for (uint32_t p = 0; p < witness_len_b; p++) {
        uint8_t op = __ldg(&b_bytes[p]);
        if (op < 128) {
            stack[sp++] =
                backend::gpu::BasisTraits<typename Basis::tag>::witness_leaf_expr(op);
        } else {
            Expr children[K_ARITY];
            #pragma unroll
            for (int k = K_ARITY - 1; k >= 0; k--) children[k] = stack[--sp];
            Expr result = Basis::combine(&state, children);
            stack[sp++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] goto degenerate;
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
        fingerprints_lo_out[tid] = 0;
        fingerprints_hi_out[tid] = 0;
        valid_out[tid] = 0;
        if (form_class_out) form_class_out[tid] = FORM_CLASS_COMPOUND;
        return;
    }
    if (Runtime::is_undef(stack[0])) {
        fingerprints_lo_out[tid] = 0;
        fingerprints_hi_out[tid] = 0;
        valid_out[tid] = 0;
        if (form_class_out) form_class_out[tid] = FORM_CLASS_COMPOUND;
        return;
    }

    {
        backend::gpu::Fp128 fp =
            backend::gpu::pool_subtree_hash<typename Basis::tag>(
                state.pool, state.pool_size, stack[0]);
        fingerprints_lo_out[tid] = fp.lo;
        fingerprints_hi_out[tid] = fp.hi;
        valid_out[tid] = 1;
        if (form_class_out) {
            form_class_out[tid] =
                classify_form<typename Basis::tag>(&state, stack[0]);
        }
    }
    return;

degenerate:
    if (Runtime::overflowed(state)) atomicAdd(overflow_count, 1);
    fingerprints_lo_out[tid] = 0;
    fingerprints_hi_out[tid] = 0;
    valid_out[tid] = 0;
    if (form_class_out) form_class_out[tid] = FORM_CLASS_COMPOUND;
}

// Back-compat alias used by the EML entry TU and older tests.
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
    uint8_t*       form_class_out,
    uint32_t*      overflow_count
) {
    frontier_join_kernel_binary_impl<Basis>(
        witnesses_a, witness_len_a, num_a,
        witnesses_b, witness_len_b, num_b,
        fingerprints_lo_out, fingerprints_hi_out,
        valid_out, form_class_out, overflow_count);
}

// One thread = one ordered (i, j, k) triple for a ternary basis.
template <class Basis>
__device__ void frontier_join_kernel_ternary_impl(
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
    using Runtime = typename Basis::runtime;
    using State = typename Runtime::state_type;
    using Expr  = typename Runtime::expr_type;

    static_assert(Basis::ARITY == 3,
        "frontier_join_kernel_ternary_impl requires Basis::ARITY == 3");

    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t plane = static_cast<uint64_t>(num_b) * num_c;
    const uint64_t total = static_cast<uint64_t>(num_a) * plane;
    if (tid >= total) return;

    uint32_t i = static_cast<uint32_t>(tid / plane);
    uint64_t rem = tid % plane;
    uint32_t j = static_cast<uint32_t>(rem / num_c);
    uint32_t k = static_cast<uint32_t>(rem % num_c);

    const uint8_t* a_bytes = &witnesses_a[static_cast<size_t>(i) * witness_len_a];
    const uint8_t* b_bytes = &witnesses_b[static_cast<size_t>(j) * witness_len_b];
    const uint8_t* c_bytes = &witnesses_c[static_cast<size_t>(k) * witness_len_c];

    State state;
    Runtime::init(&state);

    Expr stack[MAX_LEAVES + Basis::ARITY];
    int sp = 0;

    if (!frontier_eval_witness<Basis>(a_bytes, witness_len_a, &state, stack, &sp) ||
        !frontier_eval_witness<Basis>(b_bytes, witness_len_b, &state, stack, &sp) ||
        !frontier_eval_witness<Basis>(c_bytes, witness_len_c, &state, stack, &sp)) {
        if (Runtime::overflowed(state)) atomicAdd(overflow_count, 1);
        frontier_emit_invalid(tid, fingerprints_lo_out, fingerprints_hi_out,
                              valid_out, form_class_out);
        return;
    }

    {
        Expr children[Basis::ARITY];
        #pragma unroll
        for (int n = Basis::ARITY - 1; n >= 0; n--) children[n] = stack[--sp];
        Expr result = Basis::combine(&state, children);
        stack[sp++] = result;
    }

    frontier_emit_result<Basis>(tid, state, stack[0], fingerprints_lo_out,
                                fingerprints_hi_out, valid_out, form_class_out,
                                overflow_count);
}
