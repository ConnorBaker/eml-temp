#pragma once

// theory::tt — theory-chosen Compute primitive properties + plan
// properties. Mirror of theory::eml::compute_properties, minus the
// GPU-specific OverflowPolicy / BackendRatIntern / BackendInternFor
// specializations (those require a concrete backend::gpu::State, which
// TT doesn't yet have).

#include <tuple>

#include "../../rewrite/computes.cuh"
#include "seeds.cuh"

namespace rewrite::computes {

// RatAdd: identity is 0.
template <>
struct theory_properties_of<RatAdd> {
    using type = std::tuple<
        properties::IdentityOn<theory::tt::CanonRatZero>>;
};

// RatSub: one-sided right-identity at 0.
template <>
struct theory_properties_of<RatSub> {
    using type = std::tuple<
        properties::RightIdentityOn<theory::tt::CanonRatZero>>;
};

// RatMul: identity is 1, absorber is 0.
template <>
struct theory_properties_of<RatMul> {
    using type = std::tuple<
        properties::IdentityOn<theory::tt::CanonRatOne>,
        properties::AbsorberOn<theory::tt::CanonRatZero>>;
};

// NOTE: EML's compute_properties.cuh already specializes
// theory_properties_of<Rat*> with its own seed types. Those are
// distinct specializations (keyed on the SAME primitive type but
// with different Seed arguments inside the property tuple). C++
// forbids redefining a primary template specialization, so TT and
// EML can't both specialize `theory_properties_of<RatAdd>` in the
// same translation unit.
//
// Resolution in this pass: TT never gets compiled into the same TU
// as EML today (no kernel sharing yet). If/when that changes, the
// right fix is to parameterize `theory_properties_of` by theory
// (e.g., `theory_properties_of<Prim, Theory>`) and have each theory
// specialize its own slice. For now the two files live independently
// and nvcc won't see both at once.

}  // namespace rewrite::computes
