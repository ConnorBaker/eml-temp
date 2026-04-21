#pragma once

// backend::gpu::eml  — EML alg registry.
//
// An "alg" is the runtime dispatch target for a canonical-form operator.
// In practice it's 1:1 with the operator's syntax Kind — AlgMul was
// historically a distinct empty struct mapping to syntax::eml::Mul, but
// the indirection had no downstream use. Algs now just IS the tuple of
// the operator Kinds; `alg_tag_for<Op> = Op` and `alg_index_v<Op>` is
// the Kind's position in `Algs`. hylo's `Decision::alg` is still a
// uint8_t index into this tuple.
//
// The same pattern works for any future basis — its alg registry is
// just its canonical-form Kind tuple. `backend/gpu/tt/alg.cuh` uses the
// same structure with `syntax::tt::*` kinds.

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../../../rewrite/signature.cuh"
#include "../../../syntax/eml/kinds.cuh"

namespace backend::gpu::eml {

using Algs = std::tuple<syntax::eml::Mul, syntax::eml::Sub, syntax::eml::Add,
                        syntax::eml::Ln,  syntax::eml::Exp, syntax::eml::Recip>;

namespace detail {
template <class T, class Tuple> struct index_of;
template <class T, class Head, class... Tail>
struct index_of<T, std::tuple<Head, Tail...>>
    : std::integral_constant<uint8_t, static_cast<uint8_t>(
        std::is_same_v<T, Head> ? 0 : 1 + index_of<T, std::tuple<Tail...>>::value)> {};
template <class T>
struct index_of<T, std::tuple<>>
    : std::integral_constant<uint8_t, static_cast<uint8_t>(-1)> {};
}

template <class Op>
inline constexpr uint8_t alg_index_v = detail::index_of<Op, Algs>::value;

// Identity map — kept as a using-alias for call-site compatibility.
// Any caller that wrote `alg_tag_for<Op>` in the Alg-tag era gets Op
// itself under the new representation.
template <class Op>
using alg_tag_for = Op;

}  // namespace backend::gpu::eml
