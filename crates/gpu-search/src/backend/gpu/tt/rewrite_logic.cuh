#pragma once

#include "../runtime_types.cuh"
#include "supported_shapes.cuh"
#include "traits.cuh"

namespace backend::gpu::tt {

using Runtime = backend::gpu::RuntimeTypes<tt_tag, SupportedShapes>;

inline constexpr size_t kMaxSavedSlots = Runtime::kMaxSavedSlots;
using SavedFrame = typename Runtime::SavedFrame;
using Decision   = typename Runtime::Decision;
using Frame      = typename Runtime::Frame;

}  // namespace backend::gpu::tt
