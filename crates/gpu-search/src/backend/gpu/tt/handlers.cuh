#pragma once

// backend::gpu::tt — TT backend wiring. Mirrors EML's thin handler
// bundle, routing all runtime machinery through the generic backend.

#include "../../../theory/tt/seeds.cuh"
#include "../../../theory/tt/theory.cuh"
#include "../backend_bundle.cuh"
#include "alg.cuh"
#include "supported_shapes.cuh"
#include "rewrite_logic.cuh"

namespace backend::gpu::tt {

struct TtBackend
    : backend::gpu::BackendBundle<
          TtBackend,
          theory::tt::TtTheory,
          tt_tag,
          backend::gpu::tt::State,
          Decision,
          SavedFrame,
          Frame,
          backend::gpu::tt::Algs,
          backend::gpu::tt::SupportedShapes,
          backend::gpu::tt::AllKonts,
          syntax::tt::Mul,
          syntax::tt::Sub,
          syntax::tt::Add,
          syntax::tt::Ln,
          syntax::tt::Exp,
          syntax::tt::Recip> {};

using KontDispatch     = backend::gpu::KontDispatch<TtBackend>;
using AlgDispatchEntry = backend::gpu::AlgDispatch<TtBackend>;
using TtRuntime        = backend::gpu::Runtime<TtBackend, theory::tt::TtTheory>;

}  // namespace backend::gpu::tt
