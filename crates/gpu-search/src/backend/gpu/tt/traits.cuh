#pragma once

// backend::gpu::tt  — TT specialization of the `BasisTraits` primary
// template. Mirror of backend/gpu/eml/traits.cuh, but naming the TT
// syntax/theory/pool types.

#include <cstdint>
#include <tuple>
#include <utility>

#include "../../../syntax/tt/dispatch.cuh"
#include "../../../syntax/tt/expr.cuh"
#include "../../../syntax/tt/kinds.cuh"
#include "../../../theory/tt/seeds.cuh"
#include "../basis_traits.cuh"
#include "alg.cuh"
#include "pool.cuh"

namespace backend::gpu::tt {

// Tag marker the BasisTraits primary specializes on.
struct tt_tag {};

}  // namespace backend::gpu::tt

namespace backend::gpu {

template <>
struct BasisTraits<backend::gpu::tt::tt_tag> {
    using expr  = syntax::tt::Expr;
    using node  = syntax::tt::Node;
    using state = backend::gpu::tt::State;
    using kinds = syntax::tt::Kinds;
    using algs  = backend::gpu::tt::Algs;

    using rat_kind     = syntax::tt::Rat;
    using undef_kind   = syntax::tt::Undef;
    using neg_inf_kind = syntax::tt::NegInf;
    using pos_inf_kind = syntax::tt::PosInf;

    // Fast structural-hash discriminator schedule. The generic hash
    // fallback can derive this from `kinds`, but the pilot/frontier hot
    // loop needs direct range tests to preserve the old SASS shape.
    static constexpr bool hash_kinds_contiguous = true;
    static constexpr uint8_t hash_value_disc =
        syntax::tt::disc_v<syntax::tt::Rat>;
    static constexpr uint8_t hash_first_unary_disc =
        syntax::tt::disc_v<syntax::tt::Exp>;
    static constexpr uint8_t hash_last_unary_disc =
        syntax::tt::disc_v<syntax::tt::Recip>;
    static constexpr uint8_t hash_first_commutative_disc =
        syntax::tt::disc_v<syntax::tt::Add>;
    static_assert(hash_value_disc + 1 == hash_first_unary_disc,
                  "TT hash fast path assumes Rat precedes unary kinds");
    static_assert(hash_last_unary_disc + 2 == hash_first_commutative_disc,
                  "TT hash fast path assumes Sub lies between unary and commutative kinds");

    // TT rewrite coverage was landed with canonical commutative operand
    // order before hylo dispatch; keep that contract explicit.
    static constexpr bool sort_commutative_before_hylo = true;
    static constexpr uint8_t witness_leaf_vars = 3;

    struct binary_child_pair { expr lhs; expr rhs; };

    [[nodiscard]] __forceinline__ __device__
    static expr undef_expr() { return theory::tt::EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __device__
    static expr rat_zero_expr() { return theory::tt::EXPR_RAT_ZERO; }
    [[nodiscard]] __forceinline__ __device__
    static expr rat_one_expr() { return theory::tt::EXPR_RAT_ONE; }
    [[nodiscard]] __forceinline__ __device__
    static expr neg_inf_expr() { return theory::tt::EXPR_NEGINF; }
    [[nodiscard]] __forceinline__ __device__
    static expr pos_inf_expr() { return theory::tt::EXPR_POSINF; }

    template <uint8_t I>
    [[nodiscard]] __forceinline__ __device__
    static expr var_expr() {
        if constexpr (I == 0) {
            return theory::tt::EXPR_VAR0;
        } else if constexpr (I == 1) {
            return theory::tt::EXPR_VAR1;
        } else if constexpr (I == 2) {
            return theory::tt::EXPR_VAR2;
        } else {
            static_assert(I < 3, "TT only exposes Var0, Var1, and Var2");
            return theory::tt::EXPR_UNDEF;
        }
    }

    __forceinline__ __device__
    static void init_state(state* s) { backend::gpu::tt::init_state(s); }

    [[nodiscard]] __forceinline__ __device__
    static expr witness_leaf_expr(uint8_t kind) {
        return standard_witness_leaf_expr<
            backend::gpu::tt::tt_tag, witness_leaf_vars>(kind);
    }

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,
                                                 uint8_t b_disc, uint8_t b_idx) {
        return syntax::tt::commutative_needs_swap(a_disc, a_idx, b_disc, b_idx);
    }

    template <class Op, class... Args>
    [[nodiscard]] __forceinline__ __device__
    static expr intern_for(state* s, Args... args) {
        return backend::gpu::tt::intern_for<Op>(s, args...);
    }

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static expr unary_child_for(const state& s, expr a) {
        return backend::gpu::tt::unary_child(s, a.template as<Op>());
    }

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static binary_child_pair binary_children_for(const state& s, expr parent) {
        auto cp = backend::gpu::tt::binary_children(s, parent.template as<Op>());
        return { backend::gpu::tt::pool_to_expr(s, cp.lhs),
                 backend::gpu::tt::pool_to_expr(s, cp.rhs) };
    }

    [[nodiscard]] __forceinline__ __device__
    static int rat_value(state* s, expr e) {
        return s->pool[e.idx()].rat();
    }

    template <class K>
    using id_of = syntax::tt::Id<K>;

    template <class Visitor>
    [[nodiscard]] __forceinline__ __device__
    static decltype(auto) visit_expr(expr e, Visitor&& v) {
        return syntax::tt::visit_expr(e, std::forward<Visitor>(v));
    }

    [[nodiscard]] __forceinline__ __device__
    static binary_child_pair decode_prebuilt_children(const state& s, expr parent) {
        syntax::tt::Node n = s.pool[parent.idx()];
        return { backend::gpu::tt::pool_to_expr(s, n.c1()),
                 backend::gpu::tt::pool_to_expr(s, n.c2()) };
    }

    template <class Alg>
    static constexpr uint8_t alg_index_v = backend::gpu::tt::alg_index_v<Alg>;
};

}  // namespace backend::gpu
