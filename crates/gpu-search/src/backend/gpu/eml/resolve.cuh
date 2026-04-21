#pragma once

// backend::gpu::eml  — thin forwarders for the generic resolve_value
// machinery. The metafunction lives in `backend/gpu/resolve.cuh`
// (tag-parameterized); these aliases bake in `eml_tag` so the
// existing EML call sites can reference `resolve_value<E>` /
// `intern_for_unary<Op>` / `intern_for_binary<Op>` without explicit
// tag noise.

#include "../../../rewrite/expr.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../syntax/eml/expr.cuh"
#include "../../../flat_pool_machine.cuh"
#include "../resolve.cuh"
#include "match_eval.cuh"
#include "traits.cuh"

namespace backend::gpu::eml {

template <class E>
using resolve_value = backend::gpu::resolve_value<eml_tag, E>;

// Arity-specific intern wrappers. EML's Lower specializations name
// these; they forward through BasisTraits<eml_tag>::intern_for<Op>.
template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern_for_unary(backend::gpu::eml::State* s, syntax::eml::Expr a) {
    static_assert(syntax::eml::is_unary_v<Op>, "intern_for_unary on non-unary Op");
    return backend::gpu::BasisTraits<eml_tag>::template intern_for<Op>(s, a);
}

template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern_for_binary(backend::gpu::eml::State* s,
                                    syntax::eml::Expr a, syntax::eml::Expr b) {
    static_assert(syntax::eml::is_binary_v<Op>, "intern_for_binary on non-binary Op");
    return backend::gpu::BasisTraits<eml_tag>::template intern_for<Op>(s, a, b);
}

}  // namespace backend::gpu::eml
