#pragma once

// theory::tt — theory-chosen Compute primitive properties. Mirror of
// theory::eml::compute_properties, minus the GPU-specific OverflowPolicy /
// BackendRatIntern / BackendInternFor specializations (those require a
// concrete backend::gpu::State, which TT doesn't yet have — see
// DESIGN.md §"Active multi-basis workstream" for the TT backend
// follow-up).
//
// Keys theory_properties_of on (`RatXXX_<syntax::tt::Rat>`, `TtTheory`)
// so each theory's Rat instantiations get their own audit slot. With
// the library primitives parameterized on Rat, TT's Rat kinds now
// match the primitive's output_kind by construction, so the full
// `ComputePrimitiveConsistent_v` audit fires live (previously suppressed).

#include <tuple>

#include "../../rewrite/computes.cuh"
#include "seeds.cuh"

// Forward-declaration of TtTheory so the specializations below have a
// name to bind `theory_properties_of<Prim, TtTheory>` against without
// pulling in theory.cuh (which depends on this file).
namespace theory::tt {
struct TtTheory;
}

namespace rewrite::computes {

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
