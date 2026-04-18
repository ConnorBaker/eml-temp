#pragma once

// backend::gpu  — flat-pool execution machine. Exposes the per-thread
// `State` and the low-level `intern`/`intern_unary`/`intern_binary`
// helpers that the EML alg/kont handlers rely on. Uses `syntax::eml`
// handle types and `theory::eml` canonical seeds.

#include "rewrite_kernel_config.cuh"
#include "syntax/eml/expr.cuh"
#include "theory/eml/seeds.cuh"

namespace backend::gpu {

struct State {
    syntax::eml::Node pool[POOL_SIZE];
    uint8_t           pool_size;
    bool              overflow;
};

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
    s->pool_size = theory::eml::CANONICAL_COUNT;
    s->overflow  = false;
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
    if (disc_count >= INTERN_CAP || s->pool_size >= POOL_SIZE) [[unlikely]] {
        s->overflow = true;
        return theory::eml::EXPR_UNDEF;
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
        // child ordering for commutative operators" (lines 160-195):
        //   Undef/NegInf/PosInf (pri 0) < Rat (pri 1)
        //   < Var0/Var1 (pri 2) < compound ops (pri 3).
        // Tie-break within a priority class by pool idx, matching the
        // prior pool-idx-only canon so two same-priority kinds
        // canonicalize deterministically.
        uint8_t a_pri = syntax::eml::priority_of_disc(c1.disc());
        uint8_t b_pri = syntax::eml::priority_of_disc(c2.disc());
        bool swap = (a_pri > b_pri) || (a_pri == b_pri && a > b);
        if (swap) { uint8_t t = a; a = b; b = t; }
    }
    return intern(s, syntax::eml::disc_v<K>, static_cast<int8_t>(a), b);
}

// Arity-polymorphic intern wrapper. Overloaded on arg count so Op's
// arity is SFINAE-checked by the overload resolution. Per DESIGN.md
// line 1225-1226.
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

}  // namespace backend::gpu
