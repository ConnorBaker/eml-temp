#pragma once

// backend::gpu::eml  — EML specialization of the `BasisTraits` primary
// template. Exposes EML's associated types (Expr, Node, State, Kinds,
// Algs) and static bridge functions so the generic runtime layer
// (decision, hylo, konts, lower) can dispatch basis operations
// without naming EML-specific symbols directly.

#include <cstdint>
#include <tuple>
#include <utility>

#include "../../../flat_pool_machine.cuh"       // backend::gpu::eml::State, intern_for, init_state
#include "../../../syntax/eml/dispatch.cuh"     // visit_expr, Id<K>
#include "../../../syntax/eml/expr.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../theory/eml/seeds.cuh"        // EXPR_UNDEF
#include "../basis_traits.cuh"
#include "alg.cuh"                              // Algs, alg_index_v

namespace backend::gpu::eml {

// Tag type for EML — an empty marker struct the BasisTraits primary
// specializes on. Distinct from other bases' tags so
// `BasisTraits<eml_tag>` vs `BasisTraits<tt_tag>` are separate
// specializations.
struct eml_tag {};

}  // namespace backend::gpu::eml

namespace backend::gpu {

template <>
struct BasisTraits<backend::gpu::eml::eml_tag> {
    using expr  = syntax::eml::Expr;
    using node  = syntax::eml::Node;
    using state = backend::gpu::eml::State;
    using kinds = syntax::eml::Kinds;
    using algs  = backend::gpu::eml::Algs;

    // Semantic kind tags the generic match-evaluator uses to implement
    // basis-independent predicates (IsRat, IsUndef, IsFinite,
    // IsInfinite). Every basis must name its Rat + special-value
    // kinds so the generic `eval_on_expr<Tag, Pred>` specializations
    // compile without naming EML-specific symbols.
    using rat_kind     = syntax::eml::Rat;
    using undef_kind   = syntax::eml::Undef;
    using neg_inf_kind = syntax::eml::NegInf;
    using pos_inf_kind = syntax::eml::PosInf;

    // Fast structural-hash discriminator schedule. The generic hash
    // fallback can derive this from `kinds`, but the pilot/frontier hot
    // loop needs direct range tests to preserve the old SASS shape.
    static constexpr bool hash_kinds_contiguous = true;
    static constexpr uint8_t hash_value_disc =
        syntax::eml::disc_v<syntax::eml::Rat>;
    static constexpr uint8_t hash_first_unary_disc =
        syntax::eml::disc_v<syntax::eml::Exp>;
    static constexpr uint8_t hash_last_unary_disc =
        syntax::eml::disc_v<syntax::eml::Recip>;
    static constexpr uint8_t hash_first_commutative_disc =
        syntax::eml::disc_v<syntax::eml::Add>;
    static_assert(hash_value_disc + 1 == hash_first_unary_disc,
                  "EML hash fast path assumes Rat precedes unary kinds");
    static_assert(hash_last_unary_disc + 2 == hash_first_commutative_disc,
                  "EML hash fast path assumes Sub lies between unary and commutative kinds");

    // Rules for commutative operators are authored in canonical child
    // order. Intern-time canonicalization keeps storage canonical, but
    // pre-hylo canonicalization is what makes one-sided rules like
    // Mul(1, x) and Add(0, x) fire for either caller order.
    static constexpr bool sort_commutative_before_hylo = true;
    static constexpr uint8_t witness_leaf_vars = 2;

    // Pair-of-Expr returned by `binary_children_for<Op>`. A small
    // basis-local struct so the generic walker doesn't need to know
    // the basis's pool-index type. Both EML and TT return `{lhs, rhs}`
    // as already-lifted Expr handles; the generic Shape walker reads
    // `.lhs` / `.rhs` without further translation.
    struct binary_child_pair { expr lhs; expr rhs; };

    [[nodiscard]] __forceinline__ __device__
    static expr undef_expr() { return theory::eml::EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __device__
    static expr rat_zero_expr() { return theory::eml::EXPR_RAT_ZERO; }
    [[nodiscard]] __forceinline__ __device__
    static expr rat_one_expr() { return theory::eml::EXPR_RAT_ONE; }
    [[nodiscard]] __forceinline__ __device__
    static expr neg_inf_expr() { return theory::eml::EXPR_NEGINF; }
    [[nodiscard]] __forceinline__ __device__
    static expr pos_inf_expr() { return theory::eml::EXPR_POSINF; }

    template <uint8_t I>
    [[nodiscard]] __forceinline__ __device__
    static expr var_expr() {
        if constexpr (I == 0) {
            return theory::eml::EXPR_VAR0;
        } else if constexpr (I == 1) {
            return theory::eml::EXPR_VAR1;
        } else {
            static_assert(I < 2, "EML only exposes Var0 and Var1");
            return theory::eml::EXPR_UNDEF;
        }
    }

    __forceinline__ __device__
    static void init_state(state* s) { backend::gpu::eml::init_state(s); }

    [[nodiscard]] __forceinline__ __device__
    static expr witness_leaf_expr(uint8_t kind) {
        return standard_witness_leaf_expr<
            backend::gpu::eml::eml_tag, witness_leaf_vars>(kind);
    }

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,
                                                 uint8_t b_disc, uint8_t b_idx) {
        return syntax::eml::commutative_needs_swap(a_disc, a_idx, b_disc, b_idx);
    }

    template <class Op, class... Args>
    [[nodiscard]] __forceinline__ __device__
    static expr intern_for(state* s, Args... args) {
        return backend::gpu::eml::intern_for<Op>(s, args...);
    }

    // For unary Op only: decode the single child of a pre-built Op
    // node. Used by the generic AlgEntry to implement the prebuilt
    // pass-through for non-unwrap-rule unary ops.
    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static expr unary_child_for(const state& s, expr a) {
        return backend::gpu::eml::unary_child(s, a.template as<Op>());
    }

    // For binary Op only: decode both children of a pre-built Op node
    // into Expr handles. Used by the generic Shape<Op, P0, P1> walker.
    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static binary_child_pair binary_children_for(const state& s, expr parent) {
        auto cp = backend::gpu::eml::binary_children(s, parent.template as<Op>());
        return { backend::gpu::eml::pool_to_expr(s, cp.lhs),
                 backend::gpu::eml::pool_to_expr(s, cp.rhs) };
    }

    // Rat-value accessor. Caller guarantees `e` holds a Rat node;
    // generic predicate specializations gate on `disc == disc_v<rat_kind>`
    // before calling.
    [[nodiscard]] __forceinline__ __device__
    static int rat_value(state* s, expr e) {
        return s->pool[e.idx()].rat();
    }

    // `Id<K>` alias so generic dispatch visitors name the typed
    // handle without syntax-specific imports. Both bases' Id<K>
    // expose `using kind = K;` and `.erase()`, so deductive visitor
    // signatures can extract K via `IdType::kind`.
    template <class K>
    using id_of = syntax::eml::Id<K>;

    // Typed kind-dispatch: forwards to the basis's syntax::visit_expr.
    // The library's dispatch visitors (backend/gpu/dispatch_common.cuh)
    // call through this method instead of naming syntax::eml directly.
    template <class Visitor>
    [[nodiscard]] __forceinline__ __device__
    static decltype(auto) visit_expr(expr e, Visitor&& v) {
        return syntax::eml::visit_expr(e, std::forward<Visitor>(v));
    }

    // Decode a pre-built binary Op node to (lhs, rhs) Expr handles
    // given only the parent Expr's dynamic disc. Mirrors
    // `binary_children_for<Op>` but without the compile-time Op dep
    // — `dispatch_prebuilt_binary` uses this to fetch children from
    // the raw pool node before re-dispatching on the lhs's kind.
    [[nodiscard]] __forceinline__ __device__
    static binary_child_pair decode_prebuilt_children(const state& s, expr parent) {
        syntax::eml::Node n = s.pool[parent.idx()];
        return { backend::gpu::eml::pool_to_expr(s, n.c1()),
                 backend::gpu::eml::pool_to_expr(s, n.c2()) };
    }

    template <class Alg>
    static constexpr uint8_t alg_index_v = backend::gpu::eml::alg_index_v<Alg>;
};

}  // namespace backend::gpu
