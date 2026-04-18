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
#include "../decision.cuh"
#include "alg.cuh"  // alg_index_v

namespace backend::gpu::eml {

// kMaxSavedSlots is pinned by the EML theory's Plan set. Current plans
// save at most one Expr across a stage (`Sub(Ln a, Ln b)` saves `a`
// while it reciprocates `b`; PlanRecipMul uses both Saved and CarrySaved
// at size 1 each). Two slots give headroom for future plans.
constexpr size_t kMaxSavedSlots = 2;

using SavedFrame = backend::gpu::SavedFrameN<kMaxSavedSlots>;
using Decision   = backend::gpu::DecisionT<SavedFrame>;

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
