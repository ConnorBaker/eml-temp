#pragma once

// backend::gpu::eml  — EML's backend wiring. EmlBackend bundles the
// associated types the generic runtime layer reads; EmlRuntime is the
// search-basis facade. All the dispatch machinery (visitors, policy,
// sym_*) lives in `backend/gpu/dispatch_common.cuh` parameterized on
// Backend + Theory — this file just names them.

#include "../../../theory/eml/seeds.cuh"
#include "../../../theory/eml/theory.cuh"
#include "../backend_bundle.cuh"
#include "alg.cuh"
#include "supported_shapes.cuh"  // MUST precede rewrite_logic.cuh
#include "rewrite_logic.cuh"

namespace backend::gpu::eml {

struct EmlBackend
    : backend::gpu::BackendBundle<
          EmlBackend,
          theory::eml::EmlTheory,
          eml_tag,
          backend::gpu::eml::State,
          Decision,
          SavedFrame,
          Frame,
          backend::gpu::eml::Algs,
          backend::gpu::eml::SupportedShapes,
          backend::gpu::eml::AllKonts,
          syntax::eml::Mul,
          syntax::eml::Sub,
          syntax::eml::Add,
          syntax::eml::Ln,
          syntax::eml::Exp,
          syntax::eml::Recip> {};

using KontDispatch     = backend::gpu::KontDispatch<EmlBackend>;
using AlgDispatchEntry = backend::gpu::AlgDispatch<EmlBackend>;
using EmlRuntime       = backend::gpu::Runtime<EmlBackend, theory::eml::EmlTheory>;

}  // namespace backend::gpu::eml
