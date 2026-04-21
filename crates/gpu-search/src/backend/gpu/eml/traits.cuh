#pragma once

// backend::gpu::eml  — EML specialization of the `BasisTraits` primary
// template. Exposes EML's associated types (Expr, Node, State, Kinds,
// Algs) and static bridge functions so the generic runtime layer
// (decision, hylo, konts, lower) can dispatch basis operations
// without naming EML-specific symbols directly.

#include <cstdint>
#include <tuple>

#include "../../../flat_pool_machine.cuh"       // backend::gpu::eml::State, intern_for, init_state, witness_leaf_expr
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

    [[nodiscard]] __forceinline__ __device__
    static expr undef_expr() { return theory::eml::EXPR_UNDEF; }

    __forceinline__ __device__
    static void init_state(state* s) { backend::gpu::eml::init_state(s); }

    [[nodiscard]] __forceinline__ __device__
    static expr witness_leaf_expr(uint8_t kind) {
        return backend::gpu::eml::witness_leaf_expr(kind);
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

    template <class Alg>
    static constexpr uint8_t alg_index_v = backend::gpu::eml::alg_index_v<Alg>;
};

}  // namespace backend::gpu
