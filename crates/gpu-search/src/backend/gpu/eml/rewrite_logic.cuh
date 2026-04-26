#pragma once

#include "../runtime_types.cuh"
#include "traits.cuh"    // eml_tag + BasisTraits<eml_tag>
#include "supported_shapes.cuh"  // SupportedShapes tuple — must be parseable

namespace backend::gpu::eml {

using Runtime = backend::gpu::RuntimeTypes<eml_tag, SupportedShapes>;

inline constexpr size_t kMaxSavedSlots = Runtime::kMaxSavedSlots;
using SavedFrame = typename Runtime::SavedFrame;
using Decision   = typename Runtime::Decision;
using Frame      = typename Runtime::Frame;

}  // namespace backend::gpu::eml
