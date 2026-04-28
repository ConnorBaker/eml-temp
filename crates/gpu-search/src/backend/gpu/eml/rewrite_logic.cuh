#pragma once

#include "../../../rewrite/plan.cuh"
#include "../decision.cuh"
#include "traits.cuh"    // eml_tag + BasisTraits<eml_tag>
#include "supported_shapes.cuh"  // SupportedShapes tuple — must be parseable

namespace backend::gpu::eml {

inline constexpr size_t kMaxSavedSlots =
    rewrite::max_saved_slots_v<SupportedShapes>;

using SavedFrame = backend::gpu::SavedFrameN<eml_tag, kMaxSavedSlots>;
using Decision   = backend::gpu::DecisionT<eml_tag, SavedFrame>;

struct Frame {
    uint8_t kont_index;
    SavedFrame saved;
};

}  // namespace backend::gpu::eml
