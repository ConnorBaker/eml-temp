#pragma once

// backend::gpu::eml  — thin forwarder for the generic resolve_value
// machinery. The metafunction lives in `backend/gpu/resolve.cuh`
// (tag-parameterized); this alias bakes in `eml_tag` so the existing
// EML call sites can reference `resolve_value<E>` without explicit
// tag noise.

#include "../resolve.cuh"
#include "traits.cuh"

namespace backend::gpu::eml {

template <class E>
using resolve_value = backend::gpu::resolve_value<eml_tag, E>;

}  // namespace backend::gpu::eml
