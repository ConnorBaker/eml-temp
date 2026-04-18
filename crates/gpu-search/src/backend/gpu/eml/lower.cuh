#pragma once

// backend::gpu::eml  — Lower<ShapeTag> specializations.
//
// Each shape tag maps one action syntax (Return/Normalize + Ref/Canonical/
// Build/Compute) to a Decision. Lower::emit<Action>(state, bindings) reads
// the Action to drive the specific resolution, then emits either DONE
// (Return) or TAIL/CALL (Normalize<Build<...>>).

#include <type_traits>

#include "../../../rewrite/shape.cuh"
#include "../../../rewrite/action.cuh"
#include "../../../rewrite/expr.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../syntax/eml/expr.cuh"
#include "../../../flat_pool_machine.cuh"
#include "alg.cuh"
#include "rewrite_logic.cuh"
#include "match_eval.cuh"
#include "resolve.cuh"
#include "supported_shapes.cuh"

namespace backend::gpu::eml {

template <class ShapeTag> struct Lower;

// ---------- PureReturn: Return<Ref<N>> or Return<Canonical<Seed>> ----------
template <>
struct Lower<rewrite::shapes::PureReturn> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static Decision emit(backend::gpu::State* s, const Bindings<N>& b) {
        using Inner = typename rewrite::action::detail::inner_of_t<Action>;
        return done(resolve_value<Inner>::run(s, b));
    }
};

// ---------- ReturnCompute<F>: Return<Compute<F, Args...>> ----------
template <class F>
struct Lower<rewrite::shapes::ReturnCompute<F>> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static Decision emit(backend::gpu::State* s, const Bindings<N>& b) {
        using Inner = typename rewrite::action::detail::inner_of_t<Action>;
        return done(resolve_value<Inner>::run(s, b));
    }
};

// ---------- TailInto<Op>: Normalize<Build<Op, flat-args>> ----------
// All args are flat (Ref or Canonical). Emits a TAIL decision to Op's alg,
// resolving each flat arg directly.

namespace detail_tail {

template <class Build> struct tail_for;

// Unary Build<Op, Arg0>: TAIL into unary alg (no second arg).
template <class Op, class Arg0>
struct tail_for<rewrite::expr::Build<Op, Arg0>> {
    template <size_t N>
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const Bindings<N>& b) {
        syntax::eml::Expr a0 = resolve_value<Arg0>::run(s, b);
        return tail<alg_tag_for<Op>>(a0);
    }
};

// Binary Build<Op, Arg0, Arg1>: TAIL into binary alg.
template <class Op, class Arg0, class Arg1>
struct tail_for<rewrite::expr::Build<Op, Arg0, Arg1>> {
    template <size_t N>
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const Bindings<N>& b) {
        syntax::eml::Expr a0 = resolve_value<Arg0>::run(s, b);
        syntax::eml::Expr a1 = resolve_value<Arg1>::run(s, b);
        return tail<alg_tag_for<Op>>(a0, a1);
    }
};

}  // namespace detail_tail

template <class Op>
struct Lower<rewrite::shapes::TailInto<Op>> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static Decision emit(backend::gpu::State* s, const Bindings<N>& b) {
        using Inner = typename rewrite::action::detail::inner_of_t<Action>;
        return detail_tail::tail_for<Inner>::run(s, b);
    }
};

// ---------- CallTree<Plan>: Normalize<Build<...>> with nested Builds ----------
//
// A CallTree Plan lowers into a CPS chain through the hylo trampoline.
// Plans are canonicalized (in `supported_shapes.cuh`) to
// `rewrite::plan::Seq<Stage..., Tail>` form; this specialization reads
// the first Stage and emits the initial CALL, with the continuation set
// to `TreeKont<HeadStage, Rest>`. See DESIGN.md §"CPS transform:
// Plan and Stage" for the model; `rewrite/plan.cuh` for placeholder
// grammar (Slot/SavedRef/Result/BuildArgs) and the resolver library;
// `backend/gpu/konts.cuh` for TreeKont::handle.

template <class Plan>
struct Lower<rewrite::shapes::CallTree<Plan>> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static Decision emit(backend::gpu::State* s, const Bindings<N>& b) {
        using HeadStage = typename rewrite::plan::detail::plan_head_t<Plan>;
        using Rest      = typename rewrite::plan::detail::plan_tail_t<Plan>;

        // First stage's HeadExpr is resolved from Bindings only; the
        // forwarded value is unused for the first stage (resolve_head
        // would only read it if HeadExpr = Result, which the canonical
        // transform forbids at the head).
        syntax::eml::Expr head =
            HeadStage::template prepare_head<N>(s, syntax::eml::Expr{}, b);

        // arg2 encodes whether `head` is a pre-built Op node (from a
        // Build<Op, ...> HeadExpr) or a raw binding arg (from a
        // Slot/Canonical HeadExpr). Alg handlers consult this to
        // decide whether to decode `head` or apply directly.
        using HE = typename HeadStage::head_expr;
        constexpr bool head_pre_built = rewrite::plan::is_pre_built_v<HE>;
        syntax::eml::Expr arg2 = head_pre_built
            ? backend::gpu::EXPR_EMPTY
            : syntax::eml::Expr{};

        if constexpr (backend::gpu::detail::is_tail_v<HeadStage>) {
            // Degenerate plan: Seq<Tail<...>> with no Stages. TAIL into
            // Tail's alg directly; its DONE is the plan's output.
            // (Canonical transform rarely produces this — such actions
            // normally classify as TailInto<Op> — but tolerate it.)
            Decision d{};
            d.kind = Decision::TAIL;
            d.alg  = alg_index_v<typename HeadStage::alg>;
            d.val  = head;
            d.arg2 = arg2;
            return d;
        } else {
            Decision d{};
            d.kind  = Decision::CALL;
            d.alg   = alg_index_v<typename HeadStage::alg>;
            d.cont  = all_kont_index_v<backend::gpu::TreeKont<HeadStage, Rest>>;
            d.val   = head;
            d.arg2  = arg2;
            d.frame = HeadStage::template prepare_saved<N, SavedFrame>(s, b);
            return d;
        }
    }
};

// ---------- CallChain<Ops...>: unused in current rule set ----------
template <class... Ops>
struct Lower<rewrite::shapes::CallChain<Ops...>> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static Decision emit(backend::gpu::State* s, const Bindings<N>& b) {
        using Inner = typename rewrite::action::detail::inner_of_t<Action>;
        return done(resolve_value<Inner>::run(s, b));
    }
};

}  // namespace backend::gpu::eml
