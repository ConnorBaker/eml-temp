#pragma once

// backend::gpu::tt  — TT alg tag registry. Parallel to EML's:
// canonical-form operators (Mul, Sub, Add, Ln, Exp, Recip) each get
// their own tag; `Algs` is the ordered tuple (index = runtime
// Decision::alg value); `alg_index_v` / `alg_tag_for<Op>` wire them
// to syntax::tt kinds.
//
// The T (ternary search atom) itself is NOT in the canonical-form
// kind universe — it's the search-basis atom handled by the search
// kernel's combine(), not a dispatchable Op. If a future canonical
// ternary Op appears, it would be added here plus gain a
// rewrite::ternary_t arity tag.

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../../../rewrite/signature.cuh"
#include "../../../syntax/tt/kinds.cuh"

namespace backend::gpu::tt {

struct AlgMul   {};
struct AlgSub   {};
struct AlgAdd   {};
struct AlgLn    {};
struct AlgExp   {};
struct AlgRecip {};

using Algs = std::tuple<AlgMul, AlgSub, AlgAdd, AlgLn, AlgExp, AlgRecip>;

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

template <class AlgTag>
inline constexpr uint8_t alg_index_v = detail::index_of<AlgTag, Algs>::value;

template <class Op>
using alg_tag_for =
    std::conditional_t<std::is_same_v<Op, syntax::tt::Mul>,   AlgMul,
    std::conditional_t<std::is_same_v<Op, syntax::tt::Sub>,   AlgSub,
    std::conditional_t<std::is_same_v<Op, syntax::tt::Add>,   AlgAdd,
    std::conditional_t<std::is_same_v<Op, syntax::tt::Ln>,    AlgLn,
    std::conditional_t<std::is_same_v<Op, syntax::tt::Exp>,   AlgExp,
    std::conditional_t<std::is_same_v<Op, syntax::tt::Recip>, AlgRecip,
    void>>>>>>;

}  // namespace backend::gpu::tt
