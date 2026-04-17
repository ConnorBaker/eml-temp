#pragma once

#include "rewrite_kernel_config.cuh"

// Flat-pool execution machine shared by typed rewrite theories that use
// a compatible language header providing Expr/Id/Node, trait accessors,
// and canonical seeds/constants.

struct State {
    Node    pool[POOL_SIZE];
    uint8_t pool_size;
    bool    overflow;
};

template <class K>
[[nodiscard]] __forceinline__ __device__
Expr unary_child(const State& s, Id<K> id) {
    static_assert(is_unary_v<K>, "unary_child requires a unary kind");
    uint8_t ci = s.pool[id.idx()].c1();
    return s.pool[ci].to_expr(ci);
}

struct ChildPair { uint8_t lhs; uint8_t rhs; };

template <class K>
[[nodiscard]] __forceinline__ __device__
ChildPair binary_children(const State& s, Id<K> id) {
    static_assert(is_binary_v<K>, "binary_children requires a binary kind");
    Node n = s.pool[id.idx()];
    return {n.c1(), n.c2()};
}

[[nodiscard]] __forceinline__ __device__
Expr pool_to_expr(const State& s, uint8_t pool_idx) {
    return s.pool[pool_idx].to_expr(pool_idx);
}

__forceinline__ __device__ void init_state(State* s) {
    #pragma unroll
    for (uint8_t i = 0; i < CANONICAL_COUNT; i++) s->pool[i] = CANONICAL_NODES[i];
    s->pool_size = CANONICAL_COUNT;
    s->overflow = false;
}

[[nodiscard]] __forceinline__ __device__
Expr intern(State* s, uint8_t disc, int8_t c1, uint8_t c2) {
    Node target{disc, c1, c2};
    uint8_t disc_count = 0;
    for (uint8_t i = 0; i < s->pool_size; i++) {
        Node n = s->pool[i];
        if (n == target) return n.to_expr(i);
        if (n.disc() == disc) disc_count++;
    }
    if (disc_count >= INTERN_CAP || s->pool_size >= POOL_SIZE) [[unlikely]] {
        s->overflow = true;
        return EXPR_UNDEF;
    }
    uint8_t id = s->pool_size++;
    s->pool[id] = target;
    return Expr::_from_raw(disc, id);
}

template <class K>
[[nodiscard]] __forceinline__ __device__
Expr intern_unary(State* s, uint8_t c1) {
    static_assert(is_unary_v<K>, "intern_unary requires a unary kind");
    return intern(s, disc_v<K>, static_cast<int8_t>(c1), 0);
}

template <class K>
[[nodiscard]] __forceinline__ __device__
Expr intern_binary(State* s, Expr c1, Expr c2) {
    static_assert(is_binary_v<K>, "intern_binary requires a binary kind");
    uint8_t a = c1.idx(), b = c2.idx();
    if constexpr (is_commutative_v<K>) {
        if (a > b) { uint8_t t = a; a = b; b = t; }
    }
    return intern(s, disc_v<K>, static_cast<int8_t>(a), b);
}
