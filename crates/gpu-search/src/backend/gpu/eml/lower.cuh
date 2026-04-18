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
// KNOWN LIMITATION (#18, CPS Plan realization):
// This lowering pragmatically interns each nested Build inline without
// re-entering the simplifier. It is semantically WRONG for any rule whose
// correctness depends on the intermediate level being further simplified.
//
// For example, the rule `recip_mul` — Recip(Mul(a,b)) -> Mul(Recip a,
// Recip b) — requires Recip(a) / Recip(b) to be re-simplified by
// RecipCase (Recip(1)=1, Recip(0)=Undef, Recip(Recip x)=x, …). Inline
// intern skips that and emits a literal Recip(a)/Recip(b) node. That
// diverges from the hand-coded RecipCase<Mul>, and the search driver
// observes different normal forms for the same input — which shows up as
// lost hits.
//
// As a safety measure, rules that produce this shape are currently
// disabled in theory::eml (see `theory.cuh` — recip_mul is commented
// out). The remaining two CallTree-shaped rules (sub_ln_ln, add_ln_ln)
// happen to produce correct results for all tree shapes exercised by the
// K=17 mul search baseline, but they would misbehave on inputs where
// intermediate simplification is load-bearing.
//
// The fix is a proper Plan/Stage CPS transform:
//   * `resolve_head` / `resolve_barg` to materialize arguments one at a
//     time while saving the parent frame
//   * `ChainKont<Ops>` / `TreeKont<Stage, Rest>::handle` to resume after
//     each stage
//   * `tail<Op>(...)` with a continuation that completes the CallTree
// Until that lands, treat this specialization as a "best effort for flat
// Refs / Canonicals inside non-flat Builds" path.

template <class Plan>
struct Lower<rewrite::shapes::CallTree<Plan>> {
    template <class Action, size_t N>
    [[nodiscard]] __forceinline__ __device__
    static Decision emit(backend::gpu::State* s, const Bindings<N>& b) {
        using Inner = typename rewrite::action::detail::inner_of_t<Action>;
        return done(resolve_value<Inner>::run(s, b));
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
