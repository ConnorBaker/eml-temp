#pragma once

// backend::gpu::tt  — per-thread State + intern helpers for the TT
// basis. Mirror of the EML pool machine (in `flat_pool_machine.cuh`)
// but on `syntax::tt::Node` / `syntax::tt::Expr`. Shares the generic
// `backend::gpu::OverflowReason` enum defined in
// `flat_pool_machine.cuh`.

#include "../../../rewrite_kernel_config.cuh"
#include "../../../syntax/tt/expr.cuh"
#include "../../../syntax/tt/kinds.cuh"
#include "../../../theory/tt/seeds.cuh"
#include "../../../flat_pool_machine.cuh"  // for OverflowReason

namespace backend::gpu::tt {

struct State {
    syntax::tt::Node pool[POOL_SIZE];
    uint8_t          pool_size;
    bool             overflow;
    backend::gpu::OverflowReason overflow_reason;
};

// Soft cap on State footprint (same policy as EML's soft cap).
static_assert(sizeof(State) <= POOL_SIZE * sizeof(syntax::tt::Node) + 16,
              "TT State has grown beyond its soft cap; re-profile "
              "kernel register pressure and occupancy before raising "
              "the bound.");

[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr set_overflow(State* s, backend::gpu::OverflowReason r);

template <class K>
[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr unary_child(const State& s, syntax::tt::Id<K> id) {
    static_assert(syntax::tt::is_unary_v<K>, "unary_child requires a unary kind");
    uint8_t ci = s.pool[id.idx()].c1();
    return s.pool[ci].to_expr(ci);
}

struct ChildPair { uint8_t lhs; uint8_t rhs; };

template <class K>
[[nodiscard]] __forceinline__ __device__
ChildPair binary_children(const State& s, syntax::tt::Id<K> id) {
    static_assert(syntax::tt::is_binary_v<K>, "binary_children requires a binary kind");
    syntax::tt::Node n = s.pool[id.idx()];
    return {n.c1(), n.c2()};
}

[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr pool_to_expr(const State& s, uint8_t pool_idx) {
    return s.pool[pool_idx].to_expr(pool_idx);
}

__forceinline__ __device__ void init_state(State* s) {
    #pragma unroll
    for (uint8_t i = 0; i < theory::tt::CANONICAL_COUNT; i++)
        s->pool[i] = theory::tt::CANONICAL_NODES[i];
    s->pool_size       = theory::tt::CANONICAL_COUNT;
    s->overflow        = false;
    s->overflow_reason = backend::gpu::OverflowReason::None;
}

[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr set_overflow(State* s, backend::gpu::OverflowReason r) {
    s->overflow = true;
    if (s->overflow_reason == backend::gpu::OverflowReason::None) {
        s->overflow_reason = r;
    }
    return theory::tt::EXPR_UNDEF;
}

[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr intern(State* s, uint8_t disc, int8_t c1, uint8_t c2) {
    syntax::tt::Node target{disc, c1, c2};
    uint8_t disc_count = 0;
    for (uint8_t i = 0; i < s->pool_size; i++) {
        syntax::tt::Node n = s->pool[i];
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
    return syntax::tt::Expr::_from_raw(disc, id);
}

template <class K>
[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr intern_unary(State* s, uint8_t c1) {
    static_assert(syntax::tt::is_unary_v<K>, "intern_unary requires a unary kind");
    return intern(s, syntax::tt::disc_v<K>, static_cast<int8_t>(c1), 0);
}

template <class K>
[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr intern_binary(State* s, syntax::tt::Expr c1, syntax::tt::Expr c2) {
    static_assert(syntax::tt::is_binary_v<K>, "intern_binary requires a binary kind");
    uint8_t a = c1.idx(), b = c2.idx();
    if constexpr (syntax::tt::is_commutative_v<K>) {
        if (syntax::tt::commutative_needs_swap(c1.disc(), a, c2.disc(), b)) {
            uint8_t t = a; a = b; b = t;
        }
    }
    return intern(s, syntax::tt::disc_v<K>, static_cast<int8_t>(a), b);
}

// Arity-polymorphic intern wrapper. Overloaded on arg count so Op's
// arity is SFINAE-checked by overload resolution.
template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr intern_for(State* s, syntax::tt::Expr a) {
    static_assert(syntax::tt::is_unary_v<Op>, "intern_for<Op>(State*, Expr): Op must be unary");
    return intern_unary<Op>(s, a.idx());
}

template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr intern_for(State* s, syntax::tt::Expr a, syntax::tt::Expr b) {
    static_assert(syntax::tt::is_binary_v<Op>, "intern_for<Op>(State*, Expr, Expr): Op must be binary");
    return intern_binary<Op>(s, a, b);
}

// Witness leaf mapping for a ternary-variable base. Matches
// EmlSearchBasis's witness encoding but adds Var2 at index 4.
[[nodiscard]] __forceinline__ __device__
syntax::tt::Expr witness_leaf_expr(uint8_t kind) {
    switch (kind) {
        case 0: return theory::tt::EXPR_RAT_ONE;
        case 1: return theory::tt::EXPR_VAR0;
        case 2: return theory::tt::EXPR_VAR1;
        case 3: return theory::tt::EXPR_VAR2;
        case 4: return theory::tt::EXPR_NEGINF;
        default: return theory::tt::EXPR_UNDEF;
    }
}

}  // namespace backend::gpu::tt
