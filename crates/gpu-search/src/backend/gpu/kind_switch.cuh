#pragma once

// backend::gpu::  — compile-time switch over a kind universe.
//
// `switch_over_kinds<Universe>(runtime_kind, handler)` expands to a
// dense switch statement with one case per kind type in `Universe`,
// invoking `handler.template operator()<K>()` on the selected kind.

#include <cstdint>
#include <tuple>

#include "../../syntax/eml/kinds.cuh"

namespace backend::gpu {

namespace detail {

template <class Universe, class F, size_t I = 0>
struct kind_switch_impl;

template <class... Ks, class F, size_t I>
struct kind_switch_impl<std::tuple<Ks...>, F, I> {
    template <class Tuple>
    [[nodiscard]] __forceinline__ __device__
    static auto run(uint8_t d, F& f, Tuple t)
        -> decltype(f.template operator()<std::tuple_element_t<0, std::tuple<Ks...>>>()) {
        using Head = std::tuple_element_t<I, std::tuple<Ks...>>;
        if (d == disc_v<Head>) return f.template operator()<Head>();
        if constexpr (I + 1 < sizeof...(Ks)) {
            return kind_switch_impl<std::tuple<Ks...>, F, I + 1>::run(d, f, t);
        } else {
            __builtin_unreachable();
        }
    }
};

}  // namespace detail

template <class Universe, class F>
[[nodiscard]] __forceinline__ __device__
auto switch_over_kinds(uint8_t d, F&& f)
    -> decltype(detail::kind_switch_impl<Universe, F>::run(d, f, Universe{})) {
    F& ref = f;
    return detail::kind_switch_impl<Universe, F>::run(d, ref, Universe{});
}

}  // namespace backend::gpu
