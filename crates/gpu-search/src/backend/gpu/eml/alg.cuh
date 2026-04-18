#pragma once

// backend::gpu::eml  — EML alg tag registry.
//
// The `Algs` tuple declares the six EML operator tags in a fixed order;
// the index of a tag in the tuple is its runtime `Decision::alg` value.
// The hylo trampoline dispatches on this index.

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../../../rewrite/signature.cuh"
#include "../../../syntax/eml/kinds.cuh"

namespace backend::gpu::eml {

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
    std::conditional_t<std::is_same_v<Op, syntax::eml::Mul>,   AlgMul,
    std::conditional_t<std::is_same_v<Op, syntax::eml::Sub>,   AlgSub,
    std::conditional_t<std::is_same_v<Op, syntax::eml::Add>,   AlgAdd,
    std::conditional_t<std::is_same_v<Op, syntax::eml::Ln>,    AlgLn,
    std::conditional_t<std::is_same_v<Op, syntax::eml::Exp>,   AlgExp,
    std::conditional_t<std::is_same_v<Op, syntax::eml::Recip>, AlgRecip,
    void>>>>>>;

}  // namespace backend::gpu::eml
