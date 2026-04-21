#pragma once

// backend::gpu::eml  — EML's backend wiring. EmlBackend bundles the
// associated types the generic runtime layer reads; EmlRuntime is the
// search-basis facade. All the dispatch machinery (visitors, policy,
// sym_*) lives in `backend/gpu/dispatch_common.cuh` parameterized on
// Backend + Theory — this file just names them.

#include "../../../rewrite/errors.cuh"
#include "../../../theory/eml/seeds.cuh"
#include "../../../theory/eml/theory.cuh"
#include "../alg_dispatch.cuh"
#include "../dispatch_common.cuh"
#include "alg.cuh"
#include "supported_shapes.cuh"  // MUST precede rewrite_logic.cuh
#include "rewrite_logic.cuh"
#include "match_eval.cuh"
#include "lower.cuh"

namespace backend::gpu::eml {

struct EmlBackend {
    // Per-basis markers exposed to generic templates that need to
    // know "which basis am I lowering for?" — generic Lower /
    // TerminalEmit / AlgDispatch / KontDispatch / Runtime read
    // these through member aliases.
    using tag             = eml_tag;
    using state_t         = backend::gpu::eml::State;
    using decision_t      = Decision;
    using saved_frame_t   = SavedFrame;
    using frame_t         = Frame;
    using algs_tuple      = backend::gpu::eml::Algs;
    using all_konts_tuple = backend::gpu::eml::AllKonts;
    using dispatch_policy =
        backend::gpu::StandardDispatchPolicy<EmlBackend, theory::eml::EmlTheory>;
    using SupportedShapes = backend::gpu::eml::SupportedShapes;

    // Op-kind aliases so the generic `Runtime<Backend, Theory>` names
    // them without reaching into syntax::eml directly.
    using MulOp   = syntax::eml::Mul;
    using SubOp   = syntax::eml::Sub;
    using AddOp   = syntax::eml::Add;
    using LnOp    = syntax::eml::Ln;
    using ExpOp   = syntax::eml::Exp;
    using RecipOp = syntax::eml::Recip;

    template <class... Ks> using child_exprs_t = ChildExprs<Ks...>;
    template <size_t N>    using bindings_t    = Bindings<N>;

    template <class M, class Op, class... Ks>
    using MatchAppliesAt = backend::gpu::eml::MatchAppliesAt<M, Op, Ks...>;

    template <class M>
    using MatchExtractBindings = backend::gpu::eml::MatchExtractBindings<M>;

    template <class M>
    using MatchValueCheck = backend::gpu::eml::MatchValueCheck<M>;

    template <class ShapeTag>
    using Lower = backend::gpu::eml::Lower<ShapeTag>;

    template <class Op>
    using TerminalEmit = backend::gpu::TerminalEmit<EmlBackend, Op>;
};

using KontDispatch     = backend::gpu::KontDispatch<EmlBackend>;
using AlgDispatchEntry = backend::gpu::AlgDispatch<EmlBackend>;
using EmlRuntime       = backend::gpu::Runtime<EmlBackend, theory::eml::EmlTheory>;

// Every entry in Algs is a syntax Kind by construction (Algs = tuple
// of syntax Kinds per alg.cuh). Document the invariant with one
// concept check rather than six.
static_assert((syntax::eml::Kind<syntax::eml::Mul>
            && syntax::eml::Kind<syntax::eml::Sub>
            && syntax::eml::Kind<syntax::eml::Add>
            && syntax::eml::Kind<syntax::eml::Recip>
            && syntax::eml::Kind<syntax::eml::Ln>
            && syntax::eml::Kind<syntax::eml::Exp>),
    "Every Op in Algs must satisfy the syntax::eml::Kind concept.");

}  // namespace backend::gpu::eml
