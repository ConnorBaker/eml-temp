#pragma once

#include "../../../rewrite/plan.cuh"
#include "../decision.cuh"
#include "supported_shapes.cuh"
#include "traits.cuh"

namespace backend::gpu::tt {

inline constexpr size_t kMaxSavedSlots =
    rewrite::max_saved_slots_v<SupportedShapes>;

using SavedFrame = backend::gpu::SavedFrameN<tt_tag, kMaxSavedSlots>;
using Decision   = backend::gpu::DecisionT<tt_tag, SavedFrame>;

struct Frame {
    uint8_t kont_index;
    SavedFrame saved;
};

}  // namespace backend::gpu::tt
