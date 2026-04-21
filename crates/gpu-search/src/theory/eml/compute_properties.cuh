#pragma once

// theory::eml — theory-specific property specializations for the
// library's Compute primitives. The library declares theory-independent
// properties (CommutativeIn, InverseOf, Involution); this file adds
// IdentityOn / AbsorberOn whose seeds are theory-chosen (CanonRatZero,
// CanonRatOne).
//
// These properties feed the `ComputePrimitiveConsistent_v<Prim, Theory>`
// audit via `all_properties_of_t<Prim, Theory>` = library props ++
// theory props. The `Theory` parameter keeps EML's and TT's
// specializations in disjoint slots so both can coexist in a single TU.

#include <tuple>

#include "../../rewrite/computes.cuh"
#include "../../rewrite/plan.cuh"
#include "../../flat_pool_machine.cuh"
#include "../../syntax/eml/expr.cuh"
#include "seeds.cuh"

// Forward-declaration of EmlTheory lets us specialize
// `theory_properties_of<Prim, EmlTheory>` without pulling in
// theory.cuh (which depends on compute_properties.cuh). Only the name
// is needed — no member access.
namespace theory::eml {
struct EmlTheory;
}

namespace rewrite::plan {

// BackendInternFor specialization bridges the library's abstract
// `for_op<Op>(StateT*, ExprT...) -> ExprT` requirement to the EML
// backend's concrete `backend::gpu::eml::intern_for<Op>`.
template <>
struct BackendInternFor<backend::gpu::eml::State> {
    template <class Op, class... Args>
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr for_op(backend::gpu::eml::State* s, Args... args) {
        return backend::gpu::eml::intern_for<Op>(s, args...);
    }
};

}  // namespace rewrite::plan

namespace rewrite::computes {

// EML's OverflowPolicy: on Rat arithmetic overflow, return
// CanonUndef's canonical expression. Specialization resolved at
// rewrite::computes::rat_arith_result call sites.
template <>
struct OverflowPolicy<backend::gpu::eml::State> {
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr undef_expr() {
        return theory::eml::CanonUndef::expr();
    }
};

// BackendRatIntern specialization bridges the library's abstract
// `intern_rat(StateT*, int8_t) -> ExprT` requirement to the EML
// backend's concrete `backend::gpu::eml::intern(State*, disc, c1, c2)`.
// This is the pair of the OverflowPolicy above.
template <>
struct BackendRatIntern<backend::gpu::eml::State> {
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr intern_rat(backend::gpu::eml::State* s, int8_t v) {
        return backend::gpu::eml::intern(s, syntax::eml::disc_v<syntax::eml::Rat>, v, 0);
    }
};

// RatAdd: identity is 0.
template <>
struct theory_properties_of<RatAdd_<syntax::eml::Rat>, theory::eml::EmlTheory> {
    using type = std::tuple<
        properties::IdentityOn<theory::eml::CanonRatZero>>;
};

// RatSub: one-sided right-identity at 0 (x - 0 = x but 0 - x != x).
// Declared so `tests/compute_primitives.rs::rat_sub_identity_on_right_zero`
// is backed by a formal property rather than a free-standing semantic
// assertion. Non-commutative → no CommutativeIn, no full IdentityOn.
template <>
struct theory_properties_of<RatSub_<syntax::eml::Rat>, theory::eml::EmlTheory> {
    using type = std::tuple<
        properties::RightIdentityOn<theory::eml::CanonRatZero>>;
};

// RatMul: identity is 1, absorber is 0.
template <>
struct theory_properties_of<RatMul_<syntax::eml::Rat>, theory::eml::EmlTheory> {
    using type = std::tuple<
        properties::IdentityOn<theory::eml::CanonRatOne>,
        properties::AbsorberOn<theory::eml::CanonRatZero>>;
};

// Run the full (library + theory) audit once the theory props are
// declared. Keys on the EML-Rat instantiation of each primitive.
static_assert(ComputePrimitiveConsistent_v<RatAdd_<syntax::eml::Rat>, theory::eml::EmlTheory>,
              "RatAdd's full property set (library + theory) must be well-formed");
static_assert(ComputePrimitiveConsistent_v<RatSub_<syntax::eml::Rat>, theory::eml::EmlTheory>,
              "RatSub's full property set (library + theory) must be well-formed");
static_assert(ComputePrimitiveConsistent_v<RatMul_<syntax::eml::Rat>, theory::eml::EmlTheory>,
              "RatMul's full property set (library + theory) must be well-formed");
static_assert(ComputePrimitiveConsistent_v<RatNeg_<syntax::eml::Rat>, theory::eml::EmlTheory>,
              "RatNeg's full property set (library + theory) must be well-formed");

}  // namespace rewrite::computes
