#pragma once

// backend::gpu::RuntimeTypes — shared runtime frame/decision aliases
// derived from a basis tag and its supported rewrite shapes.

#include <cstddef>
#include <cstdint>

#include "../../rewrite/plan.cuh"
#include "decision.cuh"

namespace backend::gpu {

template <class Tag, class SupportedShapesT>
struct RuntimeTypes {
    static constexpr size_t kMaxSavedSlots =
        rewrite::max_saved_slots_v<SupportedShapesT>;

    using SavedFrame = backend::gpu::SavedFrameN<Tag, kMaxSavedSlots>;
    using Decision   = backend::gpu::DecisionT<Tag, SavedFrame>;

    struct Frame {
        uint8_t kont_index;
        SavedFrame saved;
    };
};

}  // namespace backend::gpu
