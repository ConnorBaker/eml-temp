#pragma once

// backend::gpu::  — generic Lower specializations.
//
// Shape-tag lowerings produce a Decision given the shape's type parameters
// and a backend-provided binding helper. These are generic across theory
// operators; theory-specific details enter only via `alg_tag_for<Op>`,
// `alg_index_v<AlgTag>`, and `kont_index_v<K>` which are expected as
// constants at the call site.

#include "../../rewrite/shape.cuh"
#include "../../rewrite/action.cuh"
#include "decision.cuh"

namespace backend::gpu {

// Primary template — each shape has a specialization with:
//   template <class Action, class Bindings>
//   __device__ static Decision emit(State*, const Bindings&);
template <class ShapeTag> struct Lower;

}  // namespace backend::gpu
