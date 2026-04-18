#pragma once

// theory::eml — theory-specific property specializations for the
// library's Compute primitives. The library declares theory-independent
// properties (CommutativeIn, InverseOf, Involution); this file adds
// IdentityOn / AbsorberOn whose seeds are theory-chosen (CanonRatZero,
// CanonRatOne).
//
// These properties feed the `ComputePrimitiveConsistent_v<Prim>` audit
// via `all_properties_of_t<Prim>` = library props ++ theory props.

#include <tuple>

#include "../../rewrite/computes.cuh"
#include "seeds.cuh"

namespace rewrite::computes {

// EML's OverflowPolicy: on Rat arithmetic overflow, return
// CanonUndef's canonical expression. Specialization resolved at
// rewrite::computes::rat_arith_result call sites.
template <>
struct OverflowPolicy<backend::gpu::State> {
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr undef_expr() {
        return theory::eml::CanonUndef::expr();
    }
};

// RatAdd: identity is 0.
template <>
struct theory_properties_of<RatAdd> {
    using type = std::tuple<
        properties::IdentityOn<theory::eml::CanonRatZero>>;
};

// RatMul: identity is 1, absorber is 0.
template <>
struct theory_properties_of<RatMul> {
    using type = std::tuple<
        properties::IdentityOn<theory::eml::CanonRatOne>,
        properties::AbsorberOn<theory::eml::CanonRatZero>>;
};

// Run the full (library + theory) audit once the theory props are
// declared.
static_assert(ComputePrimitiveConsistent_v<RatAdd>,
              "RatAdd's full property set (library + theory) must be well-formed");
static_assert(ComputePrimitiveConsistent_v<RatMul>,
              "RatMul's full property set (library + theory) must be well-formed");

}  // namespace rewrite::computes
