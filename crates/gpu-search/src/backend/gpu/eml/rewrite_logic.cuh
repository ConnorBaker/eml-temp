#pragma once

// backend::gpu::eml  — runtime-shape aliases for EML.
//
// Decision / SavedFrame / Frame types are the per-basis instantiation
// of the generic backend::gpu templates. kMaxSavedSlots is derived
// from the theory's Plan set (no manual coordination: adding a plan
// that needs a wider Saved tuple automatically widens the constant).
//
// `Decision::done(v)` / `Decision::template tail<Alg>(x, y)` factories
// live on the generic DecisionT template in backend/gpu/decision.cuh;
// they no longer need per-basis free-function wrappers here.

#include <cstdint>

#include "../../../rewrite/plan.cuh"
#include "../decision.cuh"
#include "traits.cuh"    // eml_tag + BasisTraits<eml_tag>
#include "supported_shapes.cuh"  // SupportedShapes tuple — must be parseable

namespace backend::gpu::eml {

// kMaxSavedSlots is DERIVED from the theory's Plan set, not hand-pinned.
// `rewrite::max_saved_slots_v<SupportedShapes>` walks every CallTree
// plan and returns the largest `Saved`/`CarrySaved` tuple size. A new
// plan that exceeds the previous max automatically widens the constant;
// removing plans tightens it. No manual coordination required.
constexpr size_t kMaxSavedSlots =
    rewrite::max_saved_slots_v<SupportedShapes>;

using SavedFrame = backend::gpu::SavedFrameN<eml_tag, kMaxSavedSlots>;
using Decision   = backend::gpu::DecisionT<eml_tag, SavedFrame>;

struct Frame { uint8_t kont_index; SavedFrame saved; };

}  // namespace backend::gpu::eml
