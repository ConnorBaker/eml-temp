#pragma once

// backend::gpu::eml  — Lower alias. Each shape's lowering lives in the
// generic `backend::gpu::Lower<Backend, ShapeTag>` (backend/gpu/lower.cuh);
// this file just binds `Backend = EmlBackend` so call sites can name
// `Lower<Shape>` without the extra parameter. Forward declares
// EmlBackend since the generic template is parameterized on it — the
// full definition lands in handlers.cuh, which includes this header
// via match_eval/resolve, so the alias is only instantiated at emit
// sites where the full Backend is visible.

#include "../../../rewrite/shape.cuh"
#include "../lower.cuh"

namespace backend::gpu::eml {

struct EmlBackend;

template <class ShapeTag>
using Lower = backend::gpu::Lower<EmlBackend, ShapeTag>;

}  // namespace backend::gpu::eml
