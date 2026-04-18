#pragma once

// backend::gpu::  — generic continuation machinery.
//
// ChainKont / TreeKont are library-parameterized type constructors; they
// realize the CPS-chain suffixes encoded in a Plan. Per DESIGN.md
// §"Synthesized continuations" (lines ~1772-1820):
//   * ChainKont<Ops>: continuation for `CallChain<Op, Op2, ...>` shapes.
//     Applies each Op in sequence; the final Op TAILs.
//   * TreeKont<Stage, Rest>: continuation for one stage of a CallTree
//     Plan. Invokes Stage::combine(result, frame) to build the next
//     expression, then either emits the next stage's CALL or
//     done(combined) if Rest is empty.
//
// The EML layer's `SupportedShapes` lists the concrete shape instances;
// `CollectKontsFromShapes` extracts the Kont registry from those shapes.

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../../rewrite/shape.cuh"
#include "../../rewrite/plan.cuh"
#include "../../syntax/eml/kinds.cuh"
#include "../../syntax/eml/expr.cuh"
#include "../../flat_pool_machine.cuh"
#include "decision.cuh"

namespace backend::gpu {

// Forward-declared; the EML layer instantiates them via `SupportedShapes`
// enumeration. The definitions below are fully generic.
template <class Ops>              struct ChainKont;
template <class Stage, class Rest> struct TreeKont;

// ---------- ChainKont<Ops>::handle ----------
// Per DESIGN lines 1780-1791.

template <class Ops>
struct ChainKont {
    // Unspecialized. Specific Ops are matched by the specializations below.
};

template <class First>
struct ChainKont<std::tuple<First>> {
    template <class Decision, class SF, class KontsTuple>
    [[nodiscard]] __forceinline__ __device__
    static Decision handle(State* s, syntax::eml::Expr result, const SF&) {
        // Degenerate: a single-op chain ends with a TAIL into the final op.
        Decision d{};
        d.kind = Decision::TAIL;
        d.alg  = backend::gpu::eml::alg_index_v<backend::gpu::eml::alg_tag_for<First>>;
        d.val  = result;
        d.arg2 = EXPR_EMPTY;
        return d;
    }
};

template <class First, class Second, class... Rest>
struct ChainKont<std::tuple<First, Second, Rest...>> {
    template <class Decision, class SF, class KontsTuple>
    [[nodiscard]] __forceinline__ __device__
    static Decision handle(State* s, syntax::eml::Expr result, const SF&) {
        Decision d{};
        d.kind = Decision::CALL;
        d.alg  = backend::gpu::eml::alg_index_v<backend::gpu::eml::alg_tag_for<First>>;
        d.cont = index_of_v<ChainKont<std::tuple<Second, Rest...>>, KontsTuple>;
        d.val  = result;
        d.arg2 = EXPR_EMPTY;
        return d;
    }
};

// ---------- is_tail<T> helper ----------
namespace detail {
template <class T> struct is_tail : std::false_type {};
template <class A, class H, class S>
struct is_tail<rewrite::plan::Tail<A, H, S>> : std::true_type {};
template <class T> inline constexpr bool is_tail_v = is_tail<T>::value;
}  // namespace detail

// ---------- TreeKont<Stage, Rest>::handle ----------
// Per DESIGN lines 1793-1816, extended to detect Tail-next (which must
// emit TAIL rather than CALL because Tail has no combine and its DONE
// IS the plan's output).
//
// When TreeKont fires, `result` is the prior stage's alg DONE. The
// trampoline has already popped our Frame, so `frame` is the SavedFrame
// this stage stashed at CALL time via Stage::prepare_saved.
//
// Stage::combine builds the next expression (BuildOp applied to BArgs
// resolved against frame + result). Then:
//   * Rest empty → DONE(combined).     (No more stages to run.)
//   * Next is Tail → TAIL into Tail's alg with combined as head.
//                     The alg's DONE becomes the plan's output directly.
//   * Next is Stage → CALL into Next's alg, push TreeKont<Next, NextRest>.

template <class Stage, class Rest>
struct TreeKont {
    template <class Decision, class SF, class KontsTuple>
    [[nodiscard]] __forceinline__ __device__
    static Decision handle(State* s, syntax::eml::Expr result, const SF& frame) {
        syntax::eml::Expr combined =
            Stage::template combine<SF>(s, result, frame);

        // arg2 encoding: EXPR_EMPTY when combined is a pre-built Op
        // node (combine interned via intern_for<BuildOp>), so the next
        // alg should decode it. Expr{} when combined is raw (combine
        // was Identity-forwarded — a single BArg value without
        // wrapping), so the next alg should treat it as a raw arg.
        constexpr bool combined_pre_built =
            rewrite::plan::stage_combines_to_prebuilt_v<Stage>;
        const syntax::eml::Expr arg2 =
            combined_pre_built ? EXPR_EMPTY : syntax::eml::Expr{};

        if constexpr (rewrite::plan::detail::plan_is_empty_v<Rest>) {
            Decision d{};
            d.kind = Decision::DONE;
            d.val  = combined;
            return d;
        } else {
            using Next = rewrite::plan::detail::plan_head_t<Rest>;
            if constexpr (detail::is_tail_v<Next>) {
                // Next is a Tail — emit TAIL to its alg; alg's DONE is
                // the plan's output. No Kont pushed, so carry is
                // irrelevant.
                Decision d{};
                d.kind = Decision::TAIL;
                d.alg  = backend::gpu::eml::alg_index_v<typename Next::alg>;
                d.val  = combined;
                d.arg2 = arg2;
                return d;
            } else {
                using NextRest = rewrite::plan::detail::plan_tail_t<Rest>;
                // Carry intermediate state forward into the next
                // stage's frame. For stages whose `CarrySaved` is
                // empty (the default), this produces an empty frame —
                // matching DESIGN's baseline. Non-empty CarrySaved
                // (e.g., PlanRecipMul's first stage carrying r_a)
                // populates the frame so the next stage's combine can
                // reference the carried state via SavedRef<I>.
                SF new_frame = Stage::template carry<SF>(s, result, frame);
                Decision d{};
                d.kind  = Decision::CALL;
                d.alg   = backend::gpu::eml::alg_index_v<typename Next::alg>;
                d.cont  = index_of_v<TreeKont<Next, NextRest>, KontsTuple>;
                d.val   = combined;
                d.arg2  = arg2;
                d.frame = new_frame;
                return d;
            }
        }
    }
};

// ---------- KontsFor<Shape> ----------
// Per DESIGN lines 1827-1847.

template <class ShapeTag>
struct KontsFor { using type = std::tuple<>; };

template <class Head, class Second, class... Rest>
struct KontsFor<rewrite::shapes::CallChain<Head, Second, Rest...>> {
    using rest_t = typename KontsFor<rewrite::shapes::CallChain<Second, Rest...>>::type;
    using type = decltype(std::tuple_cat(
        std::declval<std::tuple<ChainKont<std::tuple<Second, Rest...>>>>(),
        std::declval<rest_t>()));
};

template <class Only>
struct KontsFor<rewrite::shapes::CallChain<Only>> {
    using type = std::tuple<>;
};

// For CallTree<Plan>: emit one TreeKont<Stage_i, Rest_i> per Stage in
// the plan (Tail does not get a TreeKont — the preceding Stage's
// combine produces the plan's output; the trampoline recognizes that
// via the empty-Rest branch in TreeKont::handle).
namespace detail {

template <class Plan, class SoFar = std::tuple<>>
struct plan_stage_konts;

template <class SoFar>
struct plan_stage_konts<rewrite::plan::Seq<>, SoFar> {
    using type = SoFar;
};

// Stage at position 0, with rest = everything after. Matches both
// 5-arg (default CarrySaved) and 6-arg Stage forms via the CS_ template
// parameter.
template <class Alg_, class H_, class S_, class BO_, class BA_, class CS_,
          class... Rest, class SoFar>
struct plan_stage_konts<
    rewrite::plan::Seq<rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>, Rest...>,
    SoFar>
{
    using this_stage = rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>;
    using this_kont  = TreeKont<this_stage, rewrite::plan::Seq<Rest...>>;
    using appended   = decltype(std::tuple_cat(
        std::declval<SoFar>(),
        std::declval<std::tuple<this_kont>>()));
    using type = typename plan_stage_konts<
        rewrite::plan::Seq<Rest...>, appended>::type;
};

// Tail at the end — no TreeKont emitted; recursion terminates at the
// empty-Seq branch above after the Tail is consumed.
template <class Alg_, class H_, class S_, class... Rest, class SoFar>
struct plan_stage_konts<
    rewrite::plan::Seq<rewrite::plan::Tail<Alg_, H_, S_>, Rest...>,
    SoFar>
{
    // Tail is terminal; any Rest after Tail would be malformed, but we
    // tolerate it by short-circuiting: the preceding Stage's TreeKont
    // already handles the transition via combine+done.
    using type = SoFar;
};

}  // namespace detail

template <class Plan>
struct KontsFor<rewrite::shapes::CallTree<Plan>> {
    using type = typename detail::plan_stage_konts<Plan>::type;
};

// ---------- CollectKontsFromShapes ----------

template <class SupportedShapes> struct CollectKontsFromShapes;

template <class... Shapes>
struct CollectKontsFromShapes<std::tuple<Shapes...>> {
    using all_raw = decltype(std::tuple_cat(
        std::declval<typename KontsFor<Shapes>::type>()...));

    template <class Seen, class Rest> struct dedupe;
    template <class Seen> struct dedupe<Seen, std::tuple<>> { using type = Seen; };
    template <class... Seen, class Head, class... Rest>
    struct dedupe<std::tuple<Seen...>, std::tuple<Head, Rest...>>
        : std::conditional_t<
            (std::is_same_v<Head, Seen> || ...),
            dedupe<std::tuple<Seen...>, std::tuple<Rest...>>,
            dedupe<std::tuple<Seen..., Head>, std::tuple<Rest...>>> {};

    using type = typename dedupe<std::tuple<>, all_raw>::type;
};

// ---------- Index lookup ----------

template <class T, class Tuple> struct index_of;
template <class T, class Head, class... Tail>
struct index_of<T, std::tuple<Head, Tail...>>
    : std::integral_constant<uint8_t, static_cast<uint8_t>(
        std::is_same_v<T, Head> ? 0 : 1 + index_of<T, std::tuple<Tail...>>::value)> {};
template <class T> struct index_of<T, std::tuple<>>
    : std::integral_constant<uint8_t, static_cast<uint8_t>(-1)> {};
template <class T, class Tuple>
inline constexpr uint8_t index_of_v = index_of<T, Tuple>::value;

namespace detail {

template <size_t I, class KontsTuple, class Decision, class SavedFrame>
struct kont_dispatch_impl {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(State* s, uint8_t idx, syntax::eml::Expr result,
                        const SavedFrame& frame) {
        if constexpr (I < std::tuple_size_v<KontsTuple>) {
            if (idx == I) {
                using K = std::tuple_element_t<I, KontsTuple>;
                return K::template handle<Decision, SavedFrame, KontsTuple>(
                    s, result, frame);
            }
            return kont_dispatch_impl<I + 1, KontsTuple, Decision, SavedFrame>
                ::run(s, idx, result, frame);
        } else {
            __builtin_unreachable();
        }
    }
};

}  // namespace detail

}  // namespace backend::gpu
