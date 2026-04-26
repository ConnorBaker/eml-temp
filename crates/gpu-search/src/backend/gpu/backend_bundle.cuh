#pragma once

// backend::gpu::BackendBundle — shared associated-type block for a
// basis-specific GPU backend. The basis layer supplies only the pieces
// that genuinely vary (tag, theory, concrete runtime aliases, shape
// registries, and canonical-form op kinds); all handler template aliases
// are basis-neutral.

#include <cstddef>

#include "../../syntax/kind_traits.cuh"
#include "alg_dispatch.cuh"
#include "basis_traits.cuh"
#include "bindings.cuh"
#include "dispatch_common.cuh"
#include "lower.cuh"
#include "match_eval.cuh"

namespace backend::gpu {

template <class Derived,
          class Theory,
          class Tag_,
          class StateT_,
          class DecisionT_,
          class SavedFrameT_,
          class FrameT_,
          class AlgsTuple_,
          class SupportedShapesT_,
          class AllKontsTuple_,
          class MulOp_,
          class SubOp_,
          class AddOp_,
          class LnOp_,
          class ExpOp_,
          class RecipOp_>
struct BackendBundle {
    using tag             = Tag_;
    using state_t         = StateT_;
    using decision_t      = DecisionT_;
    using saved_frame_t   = SavedFrameT_;
    using frame_t         = FrameT_;
    using algs_tuple      = AlgsTuple_;
    using SupportedShapes = SupportedShapesT_;
    using all_konts_tuple = AllKontsTuple_;
    using dispatch_policy = backend::gpu::StandardDispatchPolicy<Derived, Theory>;

    using MulOp   = MulOp_;
    using SubOp   = SubOp_;
    using AddOp   = AddOp_;
    using LnOp    = LnOp_;
    using ExpOp   = ExpOp_;
    using RecipOp = RecipOp_;

    template <class... Ks>
    using child_exprs_t = backend::gpu::ChildExprs<tag, Ks...>;

    template <size_t N>
    using bindings_t = backend::gpu::Bindings<tag, N>;

    template <class M, class Op, class... Ks>
    using MatchAppliesAt = backend::gpu::MatchAppliesAt<M, Op, Ks...>;

    template <class M>
    using MatchExtractBindings = backend::gpu::MatchExtractBindings<tag, M>;

    template <class M>
    using MatchValueCheck = backend::gpu::MatchValueCheck<tag, M>;

    template <class ShapeTag>
    using Lower = backend::gpu::Lower<Derived, ShapeTag>;

    template <class Op>
    using TerminalEmit = backend::gpu::TerminalEmit<Derived, Op>;

    static_assert(syntax::KindOf<typename BasisTraits<tag>::kinds, MulOp>
               && syntax::KindOf<typename BasisTraits<tag>::kinds, SubOp>
               && syntax::KindOf<typename BasisTraits<tag>::kinds, AddOp>
               && syntax::KindOf<typename BasisTraits<tag>::kinds, LnOp>
               && syntax::KindOf<typename BasisTraits<tag>::kinds, ExpOp>
               && syntax::KindOf<typename BasisTraits<tag>::kinds, RecipOp>,
        "BackendBundle op aliases must be members of the basis's Kinds tuple.");
};

}  // namespace backend::gpu
