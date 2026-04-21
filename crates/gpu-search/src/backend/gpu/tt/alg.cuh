#pragma once

// backend::gpu::tt  — TT alg registry (1:1 with canonical-form Kinds).
// See backend/gpu/eml/alg.cuh for the rationale: alg tags used to be
// distinct empty structs, but they map 1:1 to syntax Kinds with no
// downstream use of the indirection, so `Algs` is just the tuple of
// canonical-form Kinds for the basis.

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../../../rewrite/signature.cuh"
#include "../../../syntax/tt/kinds.cuh"

namespace backend::gpu::tt {

using Algs = std::tuple<syntax::tt::Mul, syntax::tt::Sub, syntax::tt::Add,
                        syntax::tt::Ln,  syntax::tt::Exp, syntax::tt::Recip>;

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

template <class Op>
using alg_tag_for = Op;

}  // namespace backend::gpu::tt
