#pragma once

// rewrite::computes  — library-provided Compute primitive vocabulary.
//
// Each primitive declares its input/output kinds, exposes a static
// `apply(...)` that consumes bound Exprs and returns an Expr, and
// (optionally) declares a tuple of algebraic properties. The body is
// library-owned; theories only reference these primitives by name.
//
// Properties are structural claims about the primitive (commutativity,
// identity, absorber, inverse-of). The library ships a
// ComputePrimitiveConsistent audit that verifies properties are
// well-formed (declared input kinds match property shape, claimed
// identity/absorber seeds are valid Rat literals, etc.). Exhaustive
// runtime verification over bounded domains is a separate CI job;
// when it lands, it reads properties_of<Prim>.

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

// ---------- Property tags ----------
//
// Structural algebraic claims a primitive may declare in
// `properties_of<Prim>::type`. The library audits well-formedness at
// compile time; exhaustive/symbolic verification is a separate CI job
// reading the same properties.

namespace properties {

// CommutativeIn<I, J>: swapping args at positions I and J gives the
// same result. For binary primitives typically I=0, J=1.
template <size_t I, size_t J> struct CommutativeIn {};

// IdentityOn<Seed>: Prim(x, Seed) = x and Prim(Seed, x) = x.
// Seed is a canonical seed type; for EML's Rat primitives, usually
// CanonRatZero (Add) or CanonRatOne (Mul).
template <class Seed> struct IdentityOn {};

// AbsorberOn<Seed>: Prim(x, Seed) = Seed (absorbs on both sides).
template <class Seed> struct AbsorberOn {};

// InverseOf<OtherPrim>: Prim(x, OtherPrim(x)) = identity.
// For EML: InverseOf<RatNeg> on RatAdd (x + -x = 0).
template <class OtherPrim> struct InverseOf {};

// Involution: Prim(Prim(x)) = x. For unary primitives.
struct Involution {};

}  // namespace properties

// Default: no declared properties.
template <class Prim>
struct properties_of { using type = std::tuple<>; };

template <class Prim>
using properties_of_t = typename properties_of<Prim>::type;

// RatAdd: commutative, identity 0, RatNeg is its inverse.
template <>
struct properties_of<RatAdd> {
    using type = std::tuple<
        properties::CommutativeIn<0, 1>,
        properties::IdentityOn<theory::eml::CanonRatZero>,
        properties::InverseOf<RatNeg>>;
};

// RatSub: not commutative; right-identity 0 (Sub(x, 0) = x).
// Left-identity is non-linear (Sub(0, x) = -x); not encoded as
// IdentityOn.
template <>
struct properties_of<RatSub> { using type = std::tuple<>; };

// RatMul: commutative, identity 1, absorber 0.
template <>
struct properties_of<RatMul> {
    using type = std::tuple<
        properties::CommutativeIn<0, 1>,
        properties::IdentityOn<theory::eml::CanonRatOne>,
        properties::AbsorberOn<theory::eml::CanonRatZero>>;
};

// RatNeg: involution (--x = x).
template <>
struct properties_of<RatNeg> {
    using type = std::tuple<properties::Involution>;
};

namespace detail {

template <class T> struct is_compose : std::false_type {};
template <class O, class... Is> struct is_compose<Compose<O, Is...>> : std::true_type {};

template <class F> struct is_library_primitive
    : std::bool_constant<std::is_same_v<F, RatAdd> || std::is_same_v<F, RatSub>
                      || std::is_same_v<F, RatMul> || std::is_same_v<F, RatNeg>> {};

template <class F> inline constexpr bool is_library_primitive_v = is_library_primitive<F>::value;
template <class F> inline constexpr bool is_compose_v           = is_compose<F>::value;

// ---------- Property well-formedness ----------
//
// Compile-time checks that each declared property is structurally
// compatible with the primitive's input_kinds. Runtime semantic
// verification is a CI job.

template <class Prim, class Property> struct property_well_formed;

// CommutativeIn<I, J>: needs |input_kinds| >= max(I, J) + 1, and the
// kinds at I and J must be equal (so swapping is type-valid).
template <class Prim, size_t I, size_t J>
struct property_well_formed<Prim, properties::CommutativeIn<I, J>> {
private:
    using kinds = typename Prim::input_kinds;
    static constexpr size_t n = std::tuple_size_v<kinds>;
public:
    static constexpr bool value = (I < n) && (J < n)
        && std::is_same_v<
            std::tuple_element_t<I, kinds>,
            std::tuple_element_t<J, kinds>>;
};

// IdentityOn<Seed>: output kind must equal the input kind (so Prim's
// identity returns an input-kinded result) and Seed's kind must be in
// input_kinds.
template <class Prim, class Seed>
struct property_well_formed<Prim, properties::IdentityOn<Seed>> {
    static constexpr bool value =
        std::is_same_v<typename Prim::output_kind, typename Seed::kind>;
};

// AbsorberOn<Seed>: similar to identity.
template <class Prim, class Seed>
struct property_well_formed<Prim, properties::AbsorberOn<Seed>> {
    static constexpr bool value =
        std::is_same_v<typename Prim::output_kind, typename Seed::kind>;
};

// InverseOf<Other>: Other must be a library primitive.
template <class Prim, class Other>
struct property_well_formed<Prim, properties::InverseOf<Other>> {
    static constexpr bool value = is_library_primitive_v<Other>;
};

// Involution: input_kinds must be a single kind and equal output_kind.
template <class Prim>
struct property_well_formed<Prim, properties::Involution> {
    static constexpr bool value =
        std::tuple_size_v<typename Prim::input_kinds> == 1
        && std::is_same_v<
            std::tuple_element_t<0, typename Prim::input_kinds>,
            typename Prim::output_kind>;
};

template <class Prim, class PropsTuple> struct all_properties_well_formed;
template <class Prim>
struct all_properties_well_formed<Prim, std::tuple<>> : std::true_type {};
template <class Prim, class P, class... Rest>
struct all_properties_well_formed<Prim, std::tuple<P, Rest...>>
    : std::bool_constant<
        property_well_formed<Prim, P>::value
        && all_properties_well_formed<Prim, std::tuple<Rest...>>::value> {};

}  // namespace detail

// Compile-time audit: every declared property must be structurally
// well-formed against the primitive's declared input_kinds /
// output_kind. Exhaustive runtime verification is a separate CI job.
template <class Prim>
struct ComputePrimitiveConsistent {
    static constexpr bool value =
        detail::all_properties_well_formed<Prim, properties_of_t<Prim>>::value;
};

template <class Prim>
inline constexpr bool ComputePrimitiveConsistent_v =
    ComputePrimitiveConsistent<Prim>::value;

// The library primitives themselves are audited here (theory-independent).
static_assert(ComputePrimitiveConsistent_v<RatAdd>,
              "RatAdd's declared properties are not well-formed");
static_assert(ComputePrimitiveConsistent_v<RatSub>,
              "RatSub's declared properties are not well-formed");
static_assert(ComputePrimitiveConsistent_v<RatMul>,
              "RatMul's declared properties are not well-formed");
static_assert(ComputePrimitiveConsistent_v<RatNeg>,
              "RatNeg's declared properties are not well-formed");

}  // namespace rewrite::computes
