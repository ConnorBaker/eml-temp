#pragma once

// theory::tt — theory-chosen Compute primitive properties and backend
// bridges. Mirrors theory::eml::compute_properties for TT's State and
// Rat kind.
//
// Keys theory_properties_of on (`RatXXX_<syntax::tt::Rat>`, `TtTheory`)
// so each theory's Rat instantiations get their own audit slot. With
// the library primitives parameterized on Rat, TT's Rat kinds now
// match the primitive's output_kind by construction, so the full
// `ComputePrimitiveConsistent_v` audit fires live (previously suppressed).

#include <tuple>

#include "../../rewrite/computes.cuh"
#include "../../rewrite/plan.cuh"
#include "../../backend/gpu/tt/pool.cuh"
#include "../../syntax/tt/expr.cuh"
#include "seeds.cuh"

// Forward-declaration of TtTheory so the specializations below have a
// name to bind `theory_properties_of<Prim, TtTheory>` against without
// pulling in theory.cuh (which depends on this file).
namespace theory::tt {
struct TtTheory;
}

namespace rewrite::plan {

template <>
struct BackendInternFor<backend::gpu::tt::State> {
    template <class Op, class... Args>
    [[nodiscard]] __forceinline__ __device__
    static syntax::tt::Expr for_op(backend::gpu::tt::State* s, Args... args) {
        return backend::gpu::tt::intern_for<Op>(s, args...);
    }
};

}  // namespace rewrite::plan

namespace rewrite::computes {

template <>
struct OverflowPolicy<backend::gpu::tt::State> {
    [[nodiscard]] __forceinline__ __device__
    static syntax::tt::Expr undef_expr() {
        return theory::tt::CanonUndef::expr();
    }
};

template <>
struct BackendRatIntern<backend::gpu::tt::State> {
    [[nodiscard]] __forceinline__ __device__
    static syntax::tt::Expr intern_rat(backend::gpu::tt::State* s, int8_t v) {
        return backend::gpu::tt::intern(s, syntax::tt::disc_v<syntax::tt::Rat>, v, 0);
    }
};

// RatAdd: identity is 0.
template <>
struct theory_properties_of<RatAdd_<syntax::tt::Rat>, theory::tt::TtTheory> {
    using type = std::tuple<
        properties::IdentityOn<theory::tt::CanonRatZero>>;
};

// RatSub: one-sided right-identity at 0.
template <>
struct theory_properties_of<RatSub_<syntax::tt::Rat>, theory::tt::TtTheory> {
    using type = std::tuple<
        properties::RightIdentityOn<theory::tt::CanonRatZero>>;
};

// RatMul: identity is 1, absorber is 0.
template <>
struct theory_properties_of<RatMul_<syntax::tt::Rat>, theory::tt::TtTheory> {
    using type = std::tuple<
        properties::IdentityOn<theory::tt::CanonRatOne>,
        properties::AbsorberOn<theory::tt::CanonRatZero>>;
};

// Full (library + theory) audit for TT. Mirrors EML's asserts in
// theory/eml/compute_properties.cuh. Live (no longer suppressed) now
// that library primitives are Rat-parameterized — TT's CanonRatZero
// etc. match `RatAdd_<syntax::tt::Rat>::output_kind` by construction.
static_assert(ComputePrimitiveConsistent_v<RatAdd_<syntax::tt::Rat>, theory::tt::TtTheory>,
              "RatAdd's full property set (library + TT) must be well-formed");
static_assert(ComputePrimitiveConsistent_v<RatSub_<syntax::tt::Rat>, theory::tt::TtTheory>,
              "RatSub's full property set (library + TT) must be well-formed");
static_assert(ComputePrimitiveConsistent_v<RatMul_<syntax::tt::Rat>, theory::tt::TtTheory>,
              "RatMul's full property set (library + TT) must be well-formed");
static_assert(ComputePrimitiveConsistent_v<RatNeg_<syntax::tt::Rat>, theory::tt::TtTheory>,
              "RatNeg's full property set (library + TT) must be well-formed");

}  // namespace rewrite::computes
