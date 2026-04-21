#pragma once

// backend::gpu::tt  — TT specialization of the `BasisTraits` primary
// template. Mirror of backend/gpu/eml/traits.cuh, but naming the TT
// syntax/theory/pool types.

#include <cstdint>
#include <tuple>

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

    [[nodiscard]] __forceinline__ __device__
    static expr undef_expr() { return theory::tt::EXPR_UNDEF; }

    __forceinline__ __device__
    static void init_state(state* s) { backend::gpu::tt::init_state(s); }

    [[nodiscard]] __forceinline__ __device__
    static expr witness_leaf_expr(uint8_t kind) {
        return backend::gpu::tt::witness_leaf_expr(kind);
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

    template <class Alg>
    static constexpr uint8_t alg_index_v = backend::gpu::tt::alg_index_v<Alg>;
};

}  // namespace backend::gpu
