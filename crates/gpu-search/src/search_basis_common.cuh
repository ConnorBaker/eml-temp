#pragma once

#include <concepts>
#include <tuple>

#include "syntax/core.cuh"

// Common target construction for search bases. A Basis supplies runtime,
// state_type, expr_type, and small seed accessors (`var0`, `var1`, `zero`).
// The target list remains basis-local via type aliases so build.rs can keep
// checking the public Targets tuple for drift against the Rust target manifest.

namespace search_basis {

template <class Basis>
struct TargetExp {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::exp(s, Basis::var0());
    }
};

template <class Basis>
struct TargetLn {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::ln(s, Basis::var0());
    }
};

template <class Basis>
struct TargetNeg {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::sub(s, Basis::zero(), Basis::var0());
    }
};

template <class Basis>
struct TargetRecip {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::recip(s, Basis::var0());
    }
};

template <class Basis>
struct TargetSub {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::sub(s, Basis::var0(), Basis::var1());
    }
};

template <class Basis>
struct TargetAdd {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::add(s, Basis::var0(), Basis::var1());
    }
};

template <class Basis>
struct TargetMul {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::mul(s, Basis::var0(), Basis::var1());
    }
};

template <class Basis>
struct TargetDiv {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::mul(
            s,
            Basis::var0(),
            Basis::runtime::recip(s, Basis::var1()));
    }
};

template <class Basis>
struct TargetSqr {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::mul(s, Basis::var0(), Basis::var0());
    }
};

template <class Basis, class T>
concept TargetC = requires(typename Basis::state_type* s) {
    { T::build(s) } -> std::same_as<typename Basis::expr_type>;
};

template <class Basis, class... Ts>
constexpr bool all_targets_valid(std::tuple<Ts...>) {
    return (TargetC<Basis, Ts> && ...);
}

template <class Basis, class Head, class... Tail>
[[nodiscard]] __forceinline__ __device__
typename Basis::expr_type build_target_impl(
    typename Basis::state_type* s,
    uint32_t id,
    std::tuple<Head, Tail...>) {
    if (id == index_of_v<Head, typename Basis::Targets>) return Head::build(s);
    if constexpr (sizeof...(Tail) > 0)
        return build_target_impl<Basis>(s, id, std::tuple<Tail...>{});
    __builtin_unreachable();
}

template <class Basis>
[[nodiscard]] __forceinline__ __device__
typename Basis::expr_type build_target(typename Basis::state_type* s, uint32_t target_id) {
    return build_target_impl<Basis>(s, target_id, typename Basis::Targets{});
}

}  // namespace search_basis
