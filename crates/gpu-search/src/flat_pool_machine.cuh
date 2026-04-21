#pragma once

// Flat-pool execution machine.
//
// `backend::gpu::OverflowReason` is the one generic piece — a basis-
// neutral enum naming the three abort paths. Everything State-bearing
// (pool storage, intern helpers, init_state) is EML-specific because
// it names `syntax::eml::Node` / `syntax::eml::Expr` / `theory::eml`
// canonical seeds; those live in `backend::gpu::eml::` so the generic
// namespace stays pure.

#include "rewrite_kernel_config.cuh"
#include "syntax/eml/expr.cuh"
#include "theory/eml/seeds.cuh"

namespace backend::gpu {

// OverflowReason distinguishes the three causes of aborted rewriting
// so post-search diagnostics can point at the right knob.
//   None       — no overflow encountered.
//   PoolFull   — the flat pool reached POOL_SIZE; widen POOL_SIZE.
//   InternCap  — one disc hit INTERN_CAP; widen INTERN_CAP or diagnose
//                a canonicalization bug that's bloating a kind class.
//   HyloStack  — the trampoline Frame stack exceeded HYLO_STACK_SIZE;
//                widen HYLO_STACK_SIZE or trim plan depth.
enum class OverflowReason : uint8_t {
    None      = 0,
    PoolFull  = 1,
    InternCap = 2,
    HyloStack = 3,
};

}  // namespace backend::gpu

namespace backend::gpu::eml {

struct State {
    syntax::eml::Node pool[POOL_SIZE];
    uint8_t           pool_size;
    bool              overflow;
    backend::gpu::OverflowReason overflow_reason;
};

// Soft cap on State footprint. GPU local-memory pressure scales with
// this; exceeding the cap likely regresses register spills and kernel
// occupancy (baseline: ~77ms / 37 regs / 82% occupancy per DESIGN).
// Raise deliberately and re-profile if State legitimately needs to grow.
static_assert(sizeof(State) <= POOL_SIZE * sizeof(syntax::eml::Node) + 16,
              "State has grown beyond its soft cap; re-profile kernel "
              "register pressure and occupancy before raising the bound.");

// set_overflow is the single sink for overflow flagging. Keeping the
// bool `overflow` in sync with `overflow_reason` makes the existing
// `overflowed()` fast-path check unchanged while enabling reason
// inspection at post-search time.
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr set_overflow(State* s, backend::gpu::OverflowReason r);

template <class K>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr unary_child(const State& s, syntax::eml::Id<K> id) {
    static_assert(syntax::eml::is_unary_v<K>, "unary_child requires a unary kind");
    uint8_t ci = s.pool[id.idx()].c1();
    return s.pool[ci].to_expr(ci);
}

struct ChildPair { uint8_t lhs; uint8_t rhs; };

template <class K>
[[nodiscard]] __forceinline__ __device__
ChildPair binary_children(const State& s, syntax::eml::Id<K> id) {
    static_assert(syntax::eml::is_binary_v<K>, "binary_children requires a binary kind");
    syntax::eml::Node n = s.pool[id.idx()];
    return {n.c1(), n.c2()};
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr pool_to_expr(const State& s, uint8_t pool_idx) {
    return s.pool[pool_idx].to_expr(pool_idx);
}

__forceinline__ __device__ void init_state(State* s) {
    #pragma unroll
    for (uint8_t i = 0; i < theory::eml::CANONICAL_COUNT; i++)
        s->pool[i] = theory::eml::CANONICAL_NODES[i];
    s->pool_size       = theory::eml::CANONICAL_COUNT;
    s->overflow        = false;
    s->overflow_reason = backend::gpu::OverflowReason::None;
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr set_overflow(State* s, backend::gpu::OverflowReason r) {
    s->overflow = true;
    // Keep the first reason to land; later overflows in the same
    // search cascade don't overwrite a more-informative earlier cause.
    if (s->overflow_reason == backend::gpu::OverflowReason::None) {
        s->overflow_reason = r;
    }
    return theory::eml::EXPR_UNDEF;
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern(State* s, uint8_t disc, int8_t c1, uint8_t c2) {
    syntax::eml::Node target{disc, c1, c2};
    uint8_t disc_count = 0;
    for (uint8_t i = 0; i < s->pool_size; i++) {
        syntax::eml::Node n = s->pool[i];
        if (n == target) return n.to_expr(i);
        if (n.disc() == disc) disc_count++;
    }
    if (disc_count >= INTERN_CAP) [[unlikely]] {
        return set_overflow(s, backend::gpu::OverflowReason::InternCap);
    }
    if (s->pool_size >= POOL_SIZE) [[unlikely]] {
        return set_overflow(s, backend::gpu::OverflowReason::PoolFull);
    }
    uint8_t id = s->pool_size++;
    s->pool[id] = target;
    return syntax::eml::Expr::_from_raw(disc, id);
}

template <class K>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern_unary(State* s, uint8_t c1) {
    static_assert(syntax::eml::is_unary_v<K>, "intern_unary requires a unary kind");
    return intern(s, syntax::eml::disc_v<K>, static_cast<int8_t>(c1), 0);
}

template <class K>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern_binary(State* s, syntax::eml::Expr c1, syntax::eml::Expr c2) {
    static_assert(syntax::eml::is_binary_v<K>, "intern_binary requires a binary kind");
    uint8_t a = c1.idx(), b = c2.idx();
    if constexpr (syntax::eml::is_commutative_v<K>) {
        // Semantic kind-priority canonicalization per DESIGN §"Canonical
        // child ordering for commutative operators" (lines 160-195).
        // The decision rule + its property tests live in
        // syntax/eml/kinds.cuh as `commutative_needs_swap`.
        if (syntax::eml::commutative_needs_swap(c1.disc(), a, c2.disc(), b)) {
            uint8_t t = a; a = b; b = t;
        }
    }
    return intern(s, syntax::eml::disc_v<K>, static_cast<int8_t>(a), b);
}

// Arity-polymorphic intern wrapper. Overloaded on arg count so Op's
// arity is SFINAE-checked by the overload resolution.
template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern_for(State* s, syntax::eml::Expr a) {
    static_assert(syntax::eml::is_unary_v<Op>, "intern_for<Op>(State*, Expr): Op must be unary");
    return intern_unary<Op>(s, a.idx());
}

template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern_for(State* s, syntax::eml::Expr a, syntax::eml::Expr b) {
    static_assert(syntax::eml::is_binary_v<Op>, "intern_for<Op>(State*, Expr, Expr): Op must be binary");
    return intern_binary<Op>(s, a, b);
}

// Map a witness leaf-kind byte to the kernel's Expr handle for that
// leaf. Must stay in sync with the host-side LeafKind encoding and
// EmlSearchBasis::leaf_expr. EML-specific — the mapping encodes the
// EML leaf alphabet (ONE/VAR0/VAR1/NEGINF). Other bases supply their
// own witness_leaf_expr via their respective basis layer.
[[nodiscard]] __forceinline__ __device__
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

}  // namespace backend::gpu::eml
