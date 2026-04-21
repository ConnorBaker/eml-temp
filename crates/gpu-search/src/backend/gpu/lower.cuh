#pragma once

// backend::gpu  — generic Lower<Backend, ShapeTag> specializations.
// Each shape maps one action syntax (Return/Normalize + Ref/Canonical/
// Build/Compute) to a Decision. `Lower<Backend, Shape>::emit<Action>`
// reads the Action, drives the resolution, and emits DONE (Return) or
// TAIL/CALL (Normalize<Build<...>>).
//
// All basis-specific types/helpers flow through Backend's member
// types (decision_t, state_t, saved_frame_t, algs_tuple,
// all_konts_tuple, tag). Per-basis layers alias
// `Lower<ShapeTag> = backend::gpu::Lower<MyBackend, ShapeTag>` in
// their own namespace.

#include <cstddef>
#include <type_traits>

#include "../../rewrite/action.cuh"
#include "../../rewrite/expr.cuh"
#include "../../rewrite/plan.cuh"
#include "../../rewrite/shape.cuh"
#include "basis_traits.cuh"
#include "bindings.cuh"
#include "konts.cuh"
#include "resolve.cuh"

namespace backend::gpu {

template <class Backend, class ShapeTag> struct Lower;

// ---------- PureReturn: Return<Ref<N>> or Return<Canonical<Seed>> ----------
template <class Backend>
struct Lower<Backend, rewrite::shapes::PureReturn> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static typename Backend::decision_t
    emit(typename Backend::state_t* s,
         const Bindings<typename Backend::tag, N>& b) {
        using Tag   = typename Backend::tag;
        using Dec   = typename Backend::decision_t;
        using Inner = typename rewrite::action::detail::inner_of_t<Action>;
        Dec d{};
        d.kind = Dec::DONE;
        d.val  = resolve_value<Tag, Inner>::run(s, b);
        return d;
    }
};

// ---------- ReturnCompute<F>: Return<Compute<F, Args...>> ----------
template <class Backend, class F>
struct Lower<Backend, rewrite::shapes::ReturnCompute<F>> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static typename Backend::decision_t
    emit(typename Backend::state_t* s,
         const Bindings<typename Backend::tag, N>& b) {
        using Tag   = typename Backend::tag;
        using Dec   = typename Backend::decision_t;
        using Inner = typename rewrite::action::detail::inner_of_t<Action>;
        Dec d{};
        d.kind = Dec::DONE;
        d.val  = resolve_value<Tag, Inner>::run(s, b);
        return d;
    }
};

// ---------- TailInto<Op>: Normalize<Build<Op, flat-args>> ----------
namespace detail_tail {

template <class Backend, class Build> struct tail_for;

template <class Backend, class Op, class Arg0>
struct tail_for<Backend, rewrite::expr::Build<Op, Arg0>> {
    template <size_t N>
    [[nodiscard]] __forceinline__ __device__
    static typename Backend::decision_t
    run(typename Backend::state_t* s,
        const Bindings<typename Backend::tag, N>& b) {
        using Tag  = typename Backend::tag;
        using Dec  = typename Backend::decision_t;
        using Algs = typename Backend::algs_tuple;
        auto a0 = resolve_value<Tag, Arg0>::run(s, b);
        Dec d{};
        d.kind = Dec::TAIL;
        d.alg  = index_of_v<Op, Algs>;
        d.val  = a0;
        return d;
    }
};

template <class Backend, class Op, class Arg0, class Arg1>
struct tail_for<Backend, rewrite::expr::Build<Op, Arg0, Arg1>> {
    template <size_t N>
    [[nodiscard]] __forceinline__ __device__
    static typename Backend::decision_t
    run(typename Backend::state_t* s,
        const Bindings<typename Backend::tag, N>& b) {
        using Tag  = typename Backend::tag;
        using Dec  = typename Backend::decision_t;
        using Algs = typename Backend::algs_tuple;
        auto a0 = resolve_value<Tag, Arg0>::run(s, b);
        auto a1 = resolve_value<Tag, Arg1>::run(s, b);
        Dec d{};
        d.kind = Dec::TAIL;
        d.alg  = index_of_v<Op, Algs>;
        d.val  = a0;
        d.arg2 = a1;
        return d;
    }
};

}  // namespace detail_tail

template <class Backend, class Op>
struct Lower<Backend, rewrite::shapes::TailInto<Op>> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static typename Backend::decision_t
    emit(typename Backend::state_t* s,
         const Bindings<typename Backend::tag, N>& b) {
        using Inner = typename rewrite::action::detail::inner_of_t<Action>;
        return detail_tail::tail_for<Backend, Inner>::run(s, b);
    }
};

// ---------- CallTree<Plan>: Normalize<Build<...>> with nested Builds ----------
//
// Reads the first Stage of a canonical plan and emits the initial CALL
// (or TAIL for a degenerate Seq<Tail>-only plan). Continuation type is
// `TreeKont<HeadStage, Rest>`; its index is looked up in
// `Backend::all_konts_tuple`.

template <class Backend, class Plan>
struct Lower<Backend, rewrite::shapes::CallTree<Plan>> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static typename Backend::decision_t
    emit(typename Backend::state_t* s,
         const Bindings<typename Backend::tag, N>& b) {
        using Tag       = typename Backend::tag;
        using Dec       = typename Backend::decision_t;
        using SavedFr   = typename Backend::saved_frame_t;
        using Algs      = typename Backend::algs_tuple;
        using AllKonts  = typename Backend::all_konts_tuple;
        using StateT    = typename Backend::state_t;
        using ExprT     = expr_of_t<Tag>;

        using HeadStage = typename rewrite::plan::detail::plan_head_t<Plan>;
        using Rest      = typename rewrite::plan::detail::plan_tail_t<Plan>;

        ExprT head =
            HeadStage::template prepare_head<StateT, ExprT, N>(s, ExprT{}, b);

        using HE = typename HeadStage::head_expr;
        constexpr bool head_pre_built = rewrite::plan::is_pre_built_v<HE>;

        if constexpr (backend::gpu::detail::is_tail_v<HeadStage>) {
            Dec d{};
            d.kind     = Dec::TAIL;
            d.alg      = index_of_v<typename HeadStage::alg, Algs>;
            d.prebuilt = head_pre_built;
            d.val      = head;
            return d;
        } else {
            Dec d{};
            d.kind     = Dec::CALL;
            d.alg      = index_of_v<typename HeadStage::alg, Algs>;
            d.cont     = index_of_v<TreeKont<HeadStage, Rest>, AllKonts>;
            d.prebuilt = head_pre_built;
            d.val      = head;
            d.frame    = HeadStage::template prepare_saved<StateT, N, SavedFr>(s, b);
            return d;
        }
    }
};

}  // namespace backend::gpu
