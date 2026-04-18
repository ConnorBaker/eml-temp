#pragma once

// rewrite::computes  — library-provided Compute primitive vocabulary.
//
// Each primitive declares its input/output kinds and exposes a static
// `apply(...)` that consumes bound Exprs and returns an Expr. The body is
// library-owned; theories only reference these primitives by name.

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../syntax/eml/kinds.cuh"
#include "../syntax/eml/expr.cuh"
#include "../flat_pool_machine.cuh"
#include "../theory/eml/seeds.cuh"

namespace rewrite::computes {

[[nodiscard]] __forceinline__ __device__
int8_t rat_value_of(backend::gpu::State* s, syntax::eml::Expr x) {
    return s->pool[x.idx()].rat();
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr rat_arith_result(backend::gpu::State* s, int v) {
    if (v < -128 || v > 127) [[unlikely]] {
        s->overflow = true;
        return theory::eml::EXPR_UNDEF;
    }
    return backend::gpu::intern(s, syntax::eml::disc_v<syntax::eml::Rat>,
                                static_cast<int8_t>(v), 0);
}

struct RatAdd {
    using input_kinds = std::tuple<syntax::eml::Rat, syntax::eml::Rat>;
    using output_kind = syntax::eml::Rat;
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr apply(backend::gpu::State* s,
                                   syntax::eml::Expr a, syntax::eml::Expr b) {
        return rat_arith_result(s,
            static_cast<int>(rat_value_of(s, a)) + static_cast<int>(rat_value_of(s, b)));
    }
};

struct RatSub {
    using input_kinds = std::tuple<syntax::eml::Rat, syntax::eml::Rat>;
    using output_kind = syntax::eml::Rat;
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr apply(backend::gpu::State* s,
                                   syntax::eml::Expr a, syntax::eml::Expr b) {
        return rat_arith_result(s,
            static_cast<int>(rat_value_of(s, a)) - static_cast<int>(rat_value_of(s, b)));
    }
};

struct RatMul {
    using input_kinds = std::tuple<syntax::eml::Rat, syntax::eml::Rat>;
    using output_kind = syntax::eml::Rat;
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr apply(backend::gpu::State* s,
                                   syntax::eml::Expr a, syntax::eml::Expr b) {
        return rat_arith_result(s,
            static_cast<int>(rat_value_of(s, a)) * static_cast<int>(rat_value_of(s, b)));
    }
};

struct RatNeg {
    using input_kinds = std::tuple<syntax::eml::Rat>;
    using output_kind = syntax::eml::Rat;
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr apply(backend::gpu::State* s, syntax::eml::Expr a) {
        return rat_arith_result(s, -static_cast<int>(rat_value_of(s, a)));
    }
};

template <class Outer, class... Inners> struct Compose {};

namespace detail {

template <class T> struct is_compose : std::false_type {};
template <class O, class... Is> struct is_compose<Compose<O, Is...>> : std::true_type {};

template <class F> struct is_library_primitive
    : std::bool_constant<std::is_same_v<F, RatAdd> || std::is_same_v<F, RatSub>
                      || std::is_same_v<F, RatMul> || std::is_same_v<F, RatNeg>> {};

template <class F> inline constexpr bool is_library_primitive_v = is_library_primitive<F>::value;
template <class F> inline constexpr bool is_compose_v           = is_compose<F>::value;

}  // namespace detail

}  // namespace rewrite::computes
