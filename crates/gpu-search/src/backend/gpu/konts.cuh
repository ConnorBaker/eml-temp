#pragma once

// backend::gpu::  — generic continuation machinery.
//
// ChainKont / TreeKont are library-parameterized type constructors. The
// EML layer's `SupportedShapes` names the concrete shape instances; the
// library's `CollectKontsFromShapes` extracts the Kont registry from
// those shapes.

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../../rewrite/shape.cuh"
#include "../../syntax/eml/kinds.cuh"
#include "../../syntax/eml/expr.cuh"
#include "../../flat_pool_machine.cuh"
#include "decision.cuh"

namespace backend::gpu {

// Forward-declared; the EML layer specializes / uses it with its
// concrete alg-tag registry.
template <class Ops> struct ChainKont;
template <class Stage, class Rest> struct TreeKont;

// Extract the Kont set demanded by a given shape. Library-owned.
template <class ShapeTag>
struct KontsFor { using type = std::tuple<>; };

template <class Head, class Second, class... Rest>
struct KontsFor<rewrite::shapes::CallChain<Head, Second, Rest...>> {
    using rest = typename KontsFor<rewrite::shapes::CallChain<Second, Rest...>>::type;
    using type = decltype(std::tuple_cat(
        std::declval<std::tuple<ChainKont<std::tuple<Second, Rest...>>>>(),
        std::declval<rest>()));
};

template <class Only>
struct KontsFor<rewrite::shapes::CallChain<Only>> {
    using type = std::tuple<>;
};

template <class Plan>
struct KontsFor<rewrite::shapes::CallTree<Plan>> {
    using type = std::tuple<>;  // CPS plan extraction is deferred.
};

template <class SupportedShapes> struct CollectKontsFromShapes;

template <class... Shapes>
struct CollectKontsFromShapes<std::tuple<Shapes...>> {
    using all_raw = decltype(std::tuple_cat(
        std::declval<typename KontsFor<Shapes>::type>()...));

    // Deduplicate: keep first occurrence, drop subsequent duplicates.
    template <class Seen, class Rest> struct dedupe;
    template <class Seen> struct dedupe<Seen, std::tuple<>> { using type = Seen; };
    template <class... Seen, class Head, class... Rest>
    struct dedupe<std::tuple<Seen...>, std::tuple<Head, Rest...>>
        : std::conditional_t<
            (std::is_same_v<Head, Seen> || ...),
            dedupe<std::tuple<Seen...>, std::tuple<Rest...>>,
            dedupe<std::tuple<Seen..., Head>, std::tuple<Rest...>>> {};

    using type = typename dedupe<std::tuple<>, all_raw>::type;
};

template <class T, class Tuple> struct index_of;
template <class T, class Head, class... Tail>
struct index_of<T, std::tuple<Head, Tail...>>
    : std::integral_constant<uint8_t, static_cast<uint8_t>(
        std::is_same_v<T, Head> ? 0 : 1 + index_of<T, std::tuple<Tail...>>::value)> {};
template <class T> struct index_of<T, std::tuple<>>
    : std::integral_constant<uint8_t, static_cast<uint8_t>(-1)> {};
template <class T, class Tuple>
inline constexpr uint8_t index_of_v = index_of<T, Tuple>::value;

namespace detail {

template <size_t I, class KontsTuple, class Decision, class SavedFrame>
struct kont_dispatch_impl {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(State* s, uint8_t idx, Expr result, const SavedFrame& frame) {
        if constexpr (I < std::tuple_size_v<KontsTuple>) {
            if (idx == I) {
                using K = std::tuple_element_t<I, KontsTuple>;
                return K::template handle<Decision, SavedFrame>(s, result, frame);
            }
            return kont_dispatch_impl<I + 1, KontsTuple, Decision, SavedFrame>
                ::run(s, idx, result, frame);
        } else {
            __builtin_unreachable();
        }
    }
};

}  // namespace detail

}  // namespace backend::gpu
