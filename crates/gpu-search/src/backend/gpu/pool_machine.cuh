#pragma once

// backend::gpu  — generic pool machine. `FlatPool<Policy>` is the per-
// thread State struct (pool array + overflow tracking), and the free
// functions below (set_overflow, unary_child, binary_children,
// pool_to_expr, intern, intern_unary, intern_binary, intern_for) are
// the basis-neutral pool primitives each backend's State wraps.
//
// Per-basis parts stay in backend/gpu/<basis>/pool.cuh or the legacy
// backend/gpu/<basis>/pool.cuh or the legacy flat_pool_machine.cuh:
//   * a `PoolPolicy` struct exposing `Kinds`, `undef_expr()`, and
//     `commutative_needs_swap()` — the three basis-specific bits;
//   * `init_state()` (copies the basis's CANONICAL_NODES array);
//   * `witness_leaf_expr()` (basis's leaf-kind -> Expr mapping).
//
// The data layout used to be duplicated verbatim between
// `flat_pool_machine.cuh` (EML) and `tt/pool.cuh` (TT); the only real
// differences were Node's namespace and the two policy hooks. Factoring
// here cuts both files to ~40 LOC each.

#include <cstdint>

#include "overflow.cuh"
#include "../../rewrite_kernel_config.cuh"
#include "../../syntax/expr.cuh"
#include "../../syntax/kind_traits.cuh"

namespace backend::gpu {

// Policy contract (documented here; enforced at use-site via SFINAE):
//   struct PoolPolicy {
//       using Kinds = ...;                        // syntax Kinds tuple
//       static constexpr Expr undef_expr();       // basis's canonical Undef
//       static bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,
//                                          uint8_t b_disc, uint8_t b_idx);
//   };

template <class Policy>
struct FlatPool {
    using Kinds = typename Policy::Kinds;
    using Expr  = syntax::BasicExpr<Kinds>;
    using Node  = syntax::Node<Kinds>;

    Node    pool[POOL_SIZE];
    uint8_t pool_size;
    bool    overflow;
    OverflowReason overflow_reason;
};

// ---------- set_overflow ----------
// Keep the first reason to land; later overflows in the same search
// cascade don't overwrite a more-informative earlier cause.

template <class Policy>
[[nodiscard]] __forceinline__ __device__
typename FlatPool<Policy>::Expr
set_overflow(FlatPool<Policy>* s, OverflowReason r) {
    s->overflow = true;
    if (s->overflow_reason == OverflowReason::None) {
        s->overflow_reason = r;
    }
    return Policy::undef_expr();
}

// ---------- pool walkers ----------

template <class K, class Policy>
[[nodiscard]] __forceinline__ __device__
typename FlatPool<Policy>::Expr
unary_child(const FlatPool<Policy>& s,
            syntax::BasicId<typename Policy::Kinds, K> id) {
    static_assert(K::is_unary, "unary_child requires a unary kind");
    uint8_t ci = s.pool[id.idx()].c1();
    return s.pool[ci].to_expr(ci);
}

struct ChildPair { uint8_t lhs; uint8_t rhs; };

template <class K, class Policy>
[[nodiscard]] __forceinline__ __device__
ChildPair
binary_children(const FlatPool<Policy>& s,
                syntax::BasicId<typename Policy::Kinds, K> id) {
    static_assert(K::is_binary, "binary_children requires a binary kind");
    auto n = s.pool[id.idx()];
    return {n.c1(), n.c2()};
}

template <class Policy>
[[nodiscard]] __forceinline__ __device__
typename FlatPool<Policy>::Expr
pool_to_expr(const FlatPool<Policy>& s, uint8_t pool_idx) {
    return s.pool[pool_idx].to_expr(pool_idx);
}

// ---------- intern ----------

template <class Policy>
[[nodiscard]] __forceinline__ __device__
typename FlatPool<Policy>::Expr
intern(FlatPool<Policy>* s, uint8_t disc, int8_t c1, uint8_t c2) {
    using Node = typename FlatPool<Policy>::Node;
    using Expr = typename FlatPool<Policy>::Expr;
    Node target{disc, c1, c2};
    uint8_t disc_count = 0;
    for (uint8_t i = 0; i < s->pool_size; i++) {
        Node n = s->pool[i];
        if (n == target) return n.to_expr(i);
        if (n.disc() == disc) disc_count++;
    }
    if (disc_count >= INTERN_CAP) [[unlikely]] {
        return set_overflow(s, OverflowReason::InternCap);
    }
    if (s->pool_size >= POOL_SIZE) [[unlikely]] {
        return set_overflow(s, OverflowReason::PoolFull);
    }
    uint8_t id = s->pool_size++;
    s->pool[id] = target;
    return Expr::_from_raw(disc, id);
}

template <class K, class Policy>
[[nodiscard]] __forceinline__ __device__
typename FlatPool<Policy>::Expr
intern_unary(FlatPool<Policy>* s, uint8_t c1) {
    static_assert(K::is_unary, "intern_unary requires a unary kind");
    using Kinds = typename Policy::Kinds;
    return intern(s, syntax::KindTraitsFor<Kinds, K>::disc,
                  static_cast<int8_t>(c1), 0);
}

template <class K, class Policy>
[[nodiscard]] __forceinline__ __device__
typename FlatPool<Policy>::Expr
intern_binary(FlatPool<Policy>* s,
              typename FlatPool<Policy>::Expr c1,
              typename FlatPool<Policy>::Expr c2) {
    static_assert(K::is_binary, "intern_binary requires a binary kind");
    using Kinds = typename Policy::Kinds;
    uint8_t a = c1.idx(), b = c2.idx();
    if constexpr (K::is_commutative) {
        // Semantic kind-priority canonicalization per DESIGN §"Canonical
        // child ordering for commutative operators" (lines 160-195).
        // The decision rule + its property tests live in the basis's
        // syntax/<basis>/kinds.cuh as `commutative_needs_swap`;
        // Policy::commutative_needs_swap forwards to that.
        if (Policy::commutative_needs_swap(c1.disc(), a, c2.disc(), b)) {
            uint8_t t = a; a = b; b = t;
        }
    }
    return intern(s, syntax::KindTraitsFor<Kinds, K>::disc,
                  static_cast<int8_t>(a), b);
}

// Arity-polymorphic intern wrapper. Overloaded on arg count so Op's
// arity is SFINAE-checked by the overload resolution.
template <class Op, class Policy>
[[nodiscard]] __forceinline__ __device__
typename FlatPool<Policy>::Expr
intern_for(FlatPool<Policy>* s,
           typename FlatPool<Policy>::Expr a) {
    static_assert(Op::is_unary, "intern_for<Op>(State*, Expr): Op must be unary");
    return intern_unary<Op>(s, a.idx());
}

template <class Op, class Policy>
[[nodiscard]] __forceinline__ __device__
typename FlatPool<Policy>::Expr
intern_for(FlatPool<Policy>* s,
           typename FlatPool<Policy>::Expr a,
           typename FlatPool<Policy>::Expr b) {
    static_assert(Op::is_binary, "intern_for<Op>(State*, Expr, Expr): Op must be binary");
    return intern_binary<Op>(s, a, b);
}

}  // namespace backend::gpu
