#pragma once

// backend::gpu::eml — Decision / SavedFrame / Frame typedefs + the
// three Decision factories (done / tail / call) consumed by the
// framework's Lower specializations and alg entries.
//
// The hand-coded *Case<A, B> specializations, Konts, and hand-coded
// alg-handler logic were retired in favor of the declarative framework
// (DESIGN step 6 / #34 / #35).

#include <cstdint>

#include "../../../syntax/eml/expr.cuh"
#include "../../../rewrite/plan.cuh"
#include "../decision.cuh"
#include "alg.cuh"       // alg_index_v
#include "traits.cuh"    // eml_tag + BasisTraits<eml_tag>
#include "supported_shapes.cuh"  // SupportedShapes tuple — must be parseable

namespace backend::gpu::eml {

// kMaxSavedSlots is DERIVED from the theory's Plan set, not hand-pinned.
// `rewrite::max_saved_slots_v<SupportedShapes>` walks every CallTree
// plan and returns the largest `Saved`/`CarrySaved` tuple size. A new
// plan that exceeds the previous max automatically widens the constant;
// removing plans tightens it. No manual coordination required.
//
// DESIGN §1700-1718 specifies this derivation explicitly; earlier
// revisions hand-pinned the constant at 2 with a `<=` audit against
// the aggregator. The audit has been replaced by the direct
// assignment — the library aggregator IS the source of truth.
constexpr size_t kMaxSavedSlots =
    rewrite::max_saved_slots_v<SupportedShapes>;

using SavedFrame = backend::gpu::SavedFrameN<eml_tag, kMaxSavedSlots>;
using Decision   = backend::gpu::DecisionT<eml_tag, SavedFrame>;

struct Frame { uint8_t kont_index; SavedFrame saved; };

[[nodiscard]] __forceinline__ __device__
Decision done(syntax::eml::Expr v) {
    Decision d{};
    d.kind = Decision::DONE;
    d.val  = v;
    return d;
}

template <class Alg>
[[nodiscard]] __forceinline__ __device__
Decision tail(syntax::eml::Expr x, syntax::eml::Expr y = {}) {
    Decision d{};
    d.kind = Decision::TAIL;
    d.alg  = alg_index_v<Alg>;
    d.val  = x;
    d.arg2 = y;
    return d;
}

}  // namespace backend::gpu::eml
