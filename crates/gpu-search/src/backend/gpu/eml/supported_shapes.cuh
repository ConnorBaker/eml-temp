#pragma once

// backend::gpu::eml::  — shape whitelist, canonical_plan specializations,
// and the unified Kont registry for the EML backend.
//
// `SupportedShapes` is the tuple of shape tags the backend knows how to
// lower. The library's `BackendCoversTheory` audit verifies that every
// shape `ShapeOf_t` produces from the theory's rules appears here.
//
// For CallTree shapes, `ShapeOf_t` produces
// `CallTree<canonical_plan<expr::Build<...>>::type>` — i.e., the Plan
// parameter is the canonical `plan::Seq<Stage..., Tail>` form, not the
// raw action tree. Each concrete Build shape used by the theory needs a
// `canonical_plan` specialization below; derivations follow DESIGN.md
// §"CPS transform: Plan and Stage" (lines 1623-1672). The general
// `normalize_to_plan` metaprogram that would derive these automatically
// is deferred.
//
// `AllKonts` unifies the hand-coded Kont types in `rewrite_logic.cuh`
// (used by residual Cases for kind combinations the theory doesn't
// cover declaratively) with the synthesized `TreeKont<Stage, Rest>`
// types enumerated from `SupportedShapes` via
// `CollectKontsFromShapes`. The hand-coded Konts occupy the low
// indices (matching `rewrite_logic.cuh`'s local `kont_index_v`), so
// both dispatch paths agree on Kont indices for overlapping types.

#include <tuple>

#include "../../../rewrite/shape.cuh"
#include "../../../rewrite/computes.cuh"
#include "../../../rewrite/expr.cuh"
#include "../../../rewrite/action.cuh"
#include "../../../rewrite/plan.cuh"
#include "../../../rewrite/errors.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../theory/eml/seeds.cuh"
#include "../konts.cuh"
#include "alg.cuh"
// NOTE: rewrite_logic.cuh is deliberately NOT included here —
// supported_shapes.cuh must be parseable before `SavedFrame` /
// `Decision` are defined, because rewrite_logic derives `kMaxSavedSlots`
// from `rewrite::max_saved_slots_v<SupportedShapes>`. The concrete
// `KontDispatch` that needs `Decision` + `SavedFrame` is defined in
// `handlers.cuh`, which transitively includes both.

namespace backend::gpu::eml {

namespace pl  = rewrite::plan;
namespace exp = rewrite::expr;

// ---------- normalize_to_plan metaprogram (DESIGN lines 1623-1672) ----------
//
// Auto-derive canonical_plan<Build>::type from an action tree.
// Algorithm:
//   Base case (all Args flat): emit a single Tail.
//     * Unary Op: Tail<AlgFor<Op>, placeholder(A0), ()>.
//     * Binary Op: Tail<AlgFor<Op>, Build<Op, ph(A0), ph(A1)>, ()>.
//   Recursive case (one non-flat arg at position K):
//     Recurse on Args[K] -> inner_plan = Seq<..., InnerTail>.
//     Replace InnerTail with Stage whose BuildOp = outer Op, BArgs
//     reflect each outer position (Result at K, SavedRef<i> for flat
//     Ref args, Canonical<S> for flat Canonical args), Saved populated
//     with Slot<N>s from outer flat Ref args.
//     Append a new Tail<AlgFor<Op>, Result, ()>.
//   Multi-non-flat case: static_assert — hand-specialize (e.g.
//   PlanRecipMul needs Identity + CarrySaved).

namespace derive {

// ---- Flat predicate. Flat = Ref<N> or Canonical<Seed>. ----
template <class E> struct is_flat : std::false_type {};
template <int N>   struct is_flat<exp::Ref<N>>       : std::true_type {};
template <class S> struct is_flat<exp::Canonical<S>> : std::true_type {};
template <class E> inline constexpr bool is_flat_v = is_flat<E>::value;

// ---- Count non-flat args ----
template <class... Args> struct count_nonflat : std::integral_constant<size_t, 0> {};
template <class H, class... T>
struct count_nonflat<H, T...>
    : std::integral_constant<size_t,
        (is_flat_v<H> ? 0 : 1) + count_nonflat<T...>::value> {};

// ---- Find first non-flat position ----
template <size_t I, class... Args> struct first_nf;
template <size_t I> struct first_nf<I> : std::integral_constant<size_t, I> {};
template <size_t I, class H, class... T>
struct first_nf<I, H, T...>
    : std::conditional_t<is_flat_v<H>,
        first_nf<I + 1, T...>,
        std::integral_constant<size_t, I>> {};

// ---- flat_to_placeholder: Ref<N> -> Slot<N>, Canonical<S> -> Canonical<S> ----
template <class E> struct flat_to_placeholder;
template <int N>
struct flat_to_placeholder<exp::Ref<N>> { using type = pl::Slot<N>; };
template <class S>
struct flat_to_placeholder<exp::Canonical<S>> { using type = exp::Canonical<S>; };
template <class E> using flat_to_placeholder_t = typename flat_to_placeholder<E>::type;

// ---- is_slot_t: matches pl::Slot<N> only ----
// Local copy of the slot-purity predicate (audits.cuh has its own
// `rewrite::detail::is_slot` for the SupportedShapes-side audit;
// the metaprogram doesn't include audits.cuh, so we re-declare
// the predicate here as an early/local guard against Canonical
// inners on the Saved-tuple side of the two-non-flat plans).
template <class T> struct is_slot_t : std::false_type {};
template <size_t N> struct is_slot_t<pl::Slot<N>> : std::true_type {};
template <class T> inline constexpr bool is_slot_v = is_slot_t<T>::value;

// ---- base_head_expr: HeadExpr for the all-flat base case ----
// Unary: placeholder(arg). Binary: Build<Op, ph(A0), ph(A1)>.
template <class Op, class... Args> struct base_head_expr;
template <class Op, class A>
struct base_head_expr<Op, A> { using type = flat_to_placeholder_t<A>; };
template <class Op, class A0, class A1>
struct base_head_expr<Op, A0, A1> {
    using type = exp::Build<Op,
        flat_to_placeholder_t<A0>, flat_to_placeholder_t<A1>>;
};

// ---- Saved tuple built from flat Ref args of an outer Build ----
// Non-flat arg at position K is skipped (it's the recursive sub-call).
// Canonical args are skipped (they go directly in BArgs).
// Result is a std::tuple<Slot<N>...>.
//
// Behavior change (session 5): prior versions of this primary template
// silently returned `rest` for any Arg not matched by a specialization
// below (Ref / Canonical / Build). The current primary template is
// STRICT — any unmatched Arg type fails the static_assert at compile
// time. This catches metaprogram drift (e.g., a raw action tree
// starting to contain exp::Compute<...> in a Build arg position)
// instead of silently skipping such nodes. If a new Arg flavor needs
// supporting, add a specialization and extend `is_flat_v` / BArg
// resolvers to match.
template <size_t K, size_t I, class... Args> struct saved_slots_impl;
template <size_t K, size_t I>
struct saved_slots_impl<K, I> { using type = std::tuple<>; };
template <size_t K, size_t I, class H, class... T>
struct saved_slots_impl<K, I, H, T...> {
    static_assert(sizeof(H) == 0,
                  "saved_slots_impl: argument type has no specialization. "
                  "Every Build arg must be one of Ref<N>, Canonical<Seed>, "
                  "or Build<Op, ...>.");
};

// Specialize for each flat leaf case.
template <size_t K, size_t I, int N, class... T>
struct saved_slots_impl<K, I, exp::Ref<N>, T...> {
    using rest = typename saved_slots_impl<K, I + 1, T...>::type;
    using type = std::conditional_t<I == K,
        rest,   // non-flat, skip
        decltype(std::tuple_cat(
            std::declval<std::tuple<pl::Slot<N>>>(),
            std::declval<rest>()))>;
};
template <size_t K, size_t I, class S, class... T>
struct saved_slots_impl<K, I, exp::Canonical<S>, T...> {
    using rest = typename saved_slots_impl<K, I + 1, T...>::type;
    using type = rest;  // Canonicals don't save
};
template <size_t K, size_t I, class BOp, class... BArgs, class... T>
struct saved_slots_impl<K, I, exp::Build<BOp, BArgs...>, T...> {
    using rest = typename saved_slots_impl<K, I + 1, T...>::type;
    using type = rest;  // non-flat, skip
};

template <size_t K, class... Args>
using saved_slots_t = typename saved_slots_impl<K, 0, Args...>::type;

// ---- Count flat Ref args in positions [0, P) ----
// Excluding the non-flat position K (irrelevant since P<K or P>K, we
// just count Refs up to P).
template <size_t P, size_t I, class... Args> struct ref_count_before;
template <size_t P, size_t I>
struct ref_count_before<P, I> : std::integral_constant<size_t, 0> {};
template <size_t P, size_t I, int N, class... T>
struct ref_count_before<P, I, exp::Ref<N>, T...>
    : std::integral_constant<size_t,
        (I < P ? 1 : 0) + ref_count_before<P, I + 1, T...>::value> {};
template <size_t P, size_t I, class S, class... T>
struct ref_count_before<P, I, exp::Canonical<S>, T...>
    : ref_count_before<P, I + 1, T...> {};
template <size_t P, size_t I, class BOp, class... BArgs, class... T>
struct ref_count_before<P, I, exp::Build<BOp, BArgs...>, T...>
    : ref_count_before<P, I + 1, T...> {};

template <size_t P, class... Args>
inline constexpr size_t ref_count_before_v = ref_count_before<P, 0, Args...>::value;

// ---- BArg for a single outer arg ----
// At non-flat position K: Result.
// At flat Ref<N> position: SavedRef<rank_in_saved>.
// At flat Canonical<S>: Canonical<S>.
template <class Arg, size_t I, size_t K, class AllArgsTuple> struct barg_for;

template <int N, size_t I, size_t K, class... All>
struct barg_for<exp::Ref<N>, I, K, std::tuple<All...>> {
    static constexpr size_t rank = ref_count_before_v<I, All...>;
    using type = pl::SavedRef<rank>;
};
template <class S, size_t I, size_t K, class... All>
struct barg_for<exp::Canonical<S>, I, K, std::tuple<All...>> {
    using type = exp::Canonical<S>;
};
template <class BOp, class... BArgs, size_t I, size_t K, class... All>
struct barg_for<exp::Build<BOp, BArgs...>, I, K, std::tuple<All...>> {
    static_assert(I == K, "Non-flat arg outside the designated K position");
    using type = pl::Result;
};

// ---- Assemble BArgs<...> for the outer Op ----
template <size_t K, size_t I, class AllArgsTuple, class... Args> struct bargs_impl;
template <size_t K, size_t I, class AllArgsTuple>
struct bargs_impl<K, I, AllArgsTuple> { using type = pl::BuildArgs<>; };
template <size_t K, size_t I, class AllArgsTuple, class H, class... T>
struct bargs_impl<K, I, AllArgsTuple, H, T...> {
private:
    using head_barg = typename barg_for<H, I, K, AllArgsTuple>::type;
    using rest = typename bargs_impl<K, I + 1, AllArgsTuple, T...>::type;
    template <class... Es> static auto prepend_t(pl::BuildArgs<Es...>)
        -> pl::BuildArgs<head_barg, Es...>;
public:
    using type = decltype(prepend_t(std::declval<rest>()));
};

template <size_t K, class... Args>
using bargs_for_outer_t =
    typename bargs_impl<K, 0, std::tuple<Args...>, Args...>::type;

// ---- Seq tuple tricks: last / init ----
template <class Seq> struct seq_as_tuple;
template <class... Es>
struct seq_as_tuple<pl::Seq<Es...>> { using type = std::tuple<Es...>; };

template <class Tup> struct tuple_as_seq;
template <class... Ts>
struct tuple_as_seq<std::tuple<Ts...>> { using type = pl::Seq<Ts...>; };

template <class Tup> struct last_of;
template <class T>
struct last_of<std::tuple<T>> { using type = T; };
template <class H, class... Rest>
struct last_of<std::tuple<H, Rest...>> : last_of<std::tuple<Rest...>> {};

template <class Tup> struct init_of;
template <class T>
struct init_of<std::tuple<T>> { using type = std::tuple<>; };
template <class H, class... Rest>
struct init_of<std::tuple<H, Rest...>> {
    using inner = typename init_of<std::tuple<Rest...>>::type;
    using type = decltype(std::tuple_cat(
        std::declval<std::tuple<H>>(),
        std::declval<inner>()));
};

// ---- Main: build_to_plan ----
template <class Build> struct build_to_plan;

// Unary base: Build<Op, A0>, A0 flat.
template <class Op, class A0>
struct build_to_plan<exp::Build<Op, A0>> {
private:
    static_assert(count_nonflat<A0>::value <= 1,
        "build_to_plan: too many non-flat args");

    // Base: A0 flat.
    struct base {
        using head = typename base_head_expr<Op, A0>::type;
        using type = pl::Seq<pl::Tail<alg_tag_for<Op>, head, std::tuple<>>>;
    };

    // Recursive: A0 non-flat.
    struct recursive {
        using inner_plan = typename build_to_plan<A0>::type;
        using inner_tup  = typename seq_as_tuple<inner_plan>::type;
        using inner_tail = typename last_of<inner_tup>::type;
        using inner_stages_tup = typename init_of<inner_tup>::type;

        // inner_tail = Tail<InnerAlg, InnerHead, ()>.
        // new_saved: unary outer has no additional flat args to save.
        using new_saved = std::tuple<>;
        using new_bargs = pl::BuildArgs<pl::Result>;

        // Build new Stage from inner_tail's alg/head.
        template <class T> struct extract;
        template <class A, class H, class S>
        struct extract<pl::Tail<A, H, S>> {
            using new_stage = pl::Stage<A, H, new_saved, Op, new_bargs>;
        };
        using new_stage = typename extract<inner_tail>::new_stage;
        using new_tail  = pl::Tail<alg_tag_for<Op>, pl::Result, std::tuple<>>;

        using type = typename tuple_as_seq<
            decltype(std::tuple_cat(
                std::declval<inner_stages_tup>(),
                std::declval<std::tuple<new_stage, new_tail>>()))>::type;
    };

public:
    using type = typename std::conditional_t<is_flat_v<A0>,
        base, recursive>::type;
};

// Binary: Build<Op, A0, A1>.
template <class Op, class A0, class A1>
struct build_to_plan<exp::Build<Op, A0, A1>> {
private:
    static constexpr size_t nf_count = count_nonflat<A0, A1>::value;

    // Base: all flat.
    struct base {
        using head = typename base_head_expr<Op, A0, A1>::type;
        using type = pl::Seq<pl::Tail<alg_tag_for<Op>, head, std::tuple<>>>;
    };

    // Recursive: one non-flat.
    struct recursive_one {
        static constexpr size_t K = first_nf<0, A0, A1>::value;
        using inner_build = std::conditional_t<K == 0, A0, A1>;
        using inner_plan  = typename build_to_plan<inner_build>::type;
        using inner_tup   = typename seq_as_tuple<inner_plan>::type;
        using inner_tail  = typename last_of<inner_tup>::type;
        using inner_stages_tup = typename init_of<inner_tup>::type;

        using new_saved = saved_slots_t<K, A0, A1>;
        using new_bargs = bargs_for_outer_t<K, A0, A1>;

        template <class T> struct extract;
        template <class A, class H, class S>
        struct extract<pl::Tail<A, H, S>> {
            using new_stage = pl::Stage<A, H, new_saved, Op, new_bargs>;
        };
        using new_stage = typename extract<inner_tail>::new_stage;
        using new_tail  = pl::Tail<alg_tag_for<Op>, pl::Result, std::tuple<>>;

        using type = typename tuple_as_seq<
            decltype(std::tuple_cat(
                std::declval<inner_stages_tup>(),
                std::declval<std::tuple<new_stage, new_tail>>()))>::type;
    };

    // Two non-flat args. Both must decompose to unary Builds; the
    // inner arg on each side may be either flat (Ref / Canonical) or
    // a single-level-deeper unary Build whose inner is flat. Deeper
    // nesting (Build<.., Build<.., Build<.., flat>>>) falls through
    // to the UnsupportedPlanShape error at the end of this template.
    //
    // Shape taxonomy:
    //   both flat-inner:  A0 = Build<op1, flat1>, A1 = Build<op2, flat2>
    //     → 3-entry plan: s0 (op1) · s1 (op2) · Tail (Op)
    //     matches DESIGN PlanRecipMul exactly.
    //
    //   right one-deeper: A0 = Build<op1, flat1>,
    //                     A1 = Build<op2_outer, Build<op2_inner, flat2_inner>>
    //     → 4-entry plan: s0 (op1) · s1 (op2_inner) · s2 (op2_outer) · Tail (Op)
    //     s0 forwards flat2_inner raw for s1 to dispatch op2_inner on.
    //     s1 builds op2_outer(r_op2_inner) — s2 dispatches op2_outer
    //     on the decoded child (one level down from the pre-built node).
    //     s2's combine builds Op(r_op1(flat1), r_op2_outer).
    //
    //   left  one-deeper: symmetric with the sides swapped.
    //
    //   both deeper, or any Build inner with non-flat child: falls
    //   through to UnsupportedPlanShape. Hand-write a canonical_plan
    //   specialization for such a rule, or extend build_to_plan.
    //
    // In every case the outermost frame is the SavedFrame of the first
    // stage; its size must be consistent with `max_saved_slots_v<SupportedShapes>`.

    template <class B> struct decompose_unary_build_t;
    template <class UOp, class UA>
    struct decompose_unary_build_t<exp::Build<UOp, UA>> {
        using op = UOp;
        using arg = UA;
    };
    template <class B> struct is_unary_build : std::false_type {};
    template <class UOp, class UA>
    struct is_unary_build<exp::Build<UOp, UA>> : std::true_type {};
    template <class B> inline static constexpr bool is_unary_build_v =
        is_unary_build<B>::value;

    // Both inner args flat (the "baseline" two-non-flat form).
    struct recursive_two_unary {
        using d0 = decompose_unary_build_t<A0>;
        using d1 = decompose_unary_build_t<A1>;
        using op1 = typename d0::op;
        using op2 = typename d1::op;
        using fa1 = typename d0::arg;
        using fa2 = typename d1::arg;

        static_assert(is_flat_v<fa1> && is_flat_v<fa2>,
            "recursive_two_unary: both inner args must be flat.");

        using ph1 = flat_to_placeholder_t<fa1>;
        using ph2 = flat_to_placeholder_t<fa2>;

        // The Saved tuple of s0 below is `std::tuple<ph2>`, and per
        // plan.cuh's grammar Saved must contain only `Slot<N>`. If
        // `fa2` is a `Canonical<Seed>`, `flat_to_placeholder_t` keeps
        // it as a Canonical, which would silently violate the grammar.
        // The PlanSavedCanonicalFreeness audit backstops this from the
        // SupportedShapes side, but front-loading the diagnostic here
        // gives a clearer trace pointing at `recursive_two_unary` as
        // the offending derivation.
        static_assert(is_slot_v<ph2>,
            "recursive_two_unary: fa2 must be a Ref (lowering to "
            "Slot). Canonical<Seed> inners are not yet supported in "
            "Saved tuples — hand-write a canonical_plan specialization "
            "if your rule needs Canonical inners on a non-flat side.");

        using s0 = pl::Stage<
            alg_tag_for<op1>,
            ph1,
            std::tuple<ph2>,
            pl::Identity,
            pl::BuildArgs<pl::SavedRef<0>>,
            std::tuple<pl::Result>>;
        using s1 = pl::Stage<
            alg_tag_for<op2>,
            pl::Result,
            std::tuple<>,
            Op,
            pl::BuildArgs<pl::SavedRef<0>, pl::Result>>;
        using tail = pl::Tail<alg_tag_for<Op>, pl::Result, std::tuple<>>;
        using type = pl::Seq<s0, s1, tail>;
    };

    // A0 = Build<op1, flat1> (simple), A1 = Build<op2_outer, Build<op2_inner, flat2_inner>>.
    // Inserts an extra stage s2 for op2_outer between s1 (op2_inner) and
    // the Tail. r_op1(flat1) is carried via CarrySaved<SavedRef<0>>
    // across s1 so s2's final combine can reference it as SavedRef<0>.
    struct recursive_two_right_deep {
        using d0 = decompose_unary_build_t<A0>;
        using op1 = typename d0::op;
        using fa1 = typename d0::arg;

        using d1 = decompose_unary_build_t<A1>;  // Build<op2_outer, Build<...>>
        using op2_outer = typename d1::op;
        using inner_of_a1 = typename d1::arg;    // must be Build<op2_inner, flat>
        static_assert(is_unary_build_v<inner_of_a1>,
            "recursive_two_right_deep: A1's inner arg must itself be a "
            "unary Build. Deeper nesting is not supported by the current "
            "metaprogram.");
        using d_inner1 = decompose_unary_build_t<inner_of_a1>;
        using op2_inner = typename d_inner1::op;
        using fa2_inner = typename d_inner1::arg;
        static_assert(is_flat_v<fa1> && is_flat_v<fa2_inner>,
            "recursive_two_right_deep: flats required at the bottom of "
            "each unary chain.");

        using ph1  = flat_to_placeholder_t<fa1>;
        using ph2i = flat_to_placeholder_t<fa2_inner>;

        // Mirror of recursive_two_unary's slot-purity check:
        // s0 below has `Saved = std::tuple<ph2i>` and the grammar
        // requires Slot. A Canonical fa2_inner would slip through
        // `is_flat_v` but break the Saved invariant.
        static_assert(is_slot_v<ph2i>,
            "recursive_two_right_deep: fa2_inner must be a Ref (Slot). "
            "Canonical<Seed> inners are not yet supported on the "
            "deep side — hand-write a canonical_plan specialization.");

        // has_unwrap_rule gate (mirrors PlanRecipMul's rationale):
        // if op2_outer declares `has_unwrap_rule`, pre-building
        // op2_outer(r_op2_inner) in s1's combine and then dispatching
        // AlgFor<op2_outer> in s2 would cause the unwrap rule to fire
        // and strip a level (DESIGN Part IV "has_unwrap_rule"). For EML,
        // Recip is the only unwrap-eligible op; the theory has no rule
        // that emits a right-deep plan with Recip as the deep outer
        // today, so this is a latent guard. Tripping it surfaces the
        // forbidden shape at compile time rather than silently
        // mis-normalizing at runtime.
        static_assert(!rewrite::plan::has_unwrap_rule<op2_outer>::value,
            "recursive_two_right_deep: op2_outer must not declare "
            "`has_unwrap_rule` — pre-building its node would trigger "
            "the unwrap rule and produce a wrong canonical form. "
            "Either hand-write a canonical_plan specialization using "
            "Identity + CarrySaved for this shape, or extend "
            "build_to_plan with an unwrap-aware emitter.");

        // s0: dispatch op1(ph1); save ph2_inner for later; combine Identity
        //     (forward SavedRef<0>=ph2_inner raw); carry r_op1 forward.
        using s0 = pl::Stage<
            alg_tag_for<op1>,
            ph1,
            std::tuple<ph2i>,
            pl::Identity,
            pl::BuildArgs<pl::SavedRef<0>>,
            std::tuple<pl::Result>>;
        // s1: dispatch op2_inner on raw ph2_inner. combine builds
        //     op2_outer(Result=r_op2_inner). carry r_op1 forward.
        using s1 = pl::Stage<
            alg_tag_for<op2_inner>,
            pl::Result,
            std::tuple<>,
            op2_outer,
            pl::BuildArgs<pl::Result>,
            std::tuple<pl::SavedRef<0>>>;
        // s2: dispatch op2_outer on the pre-built node (decodes its
        //     child). combine builds Op(r_op1, Result=r_op2_outer).
        using s2 = pl::Stage<
            alg_tag_for<op2_outer>,
            pl::Result,
            std::tuple<>,
            Op,
            pl::BuildArgs<pl::SavedRef<0>, pl::Result>>;
        using tail = pl::Tail<alg_tag_for<Op>, pl::Result, std::tuple<>>;
        using type = pl::Seq<s0, s1, s2, tail>;
    };

    // A0 = Build<op1_outer, Build<op1_inner, flat1_inner>>, A1 = Build<op2, flat2>.
    // Mirror of recursive_two_right_deep.
    struct recursive_two_left_deep {
        using d0 = decompose_unary_build_t<A0>;  // Build<op1_outer, Build<...>>
        using op1_outer = typename d0::op;
        using inner_of_a0 = typename d0::arg;
        static_assert(is_unary_build_v<inner_of_a0>,
            "recursive_two_left_deep: A0's inner arg must itself be a "
            "unary Build. Deeper nesting is not supported.");
        using d_inner0 = decompose_unary_build_t<inner_of_a0>;
        using op1_inner = typename d_inner0::op;
        using fa1_inner = typename d_inner0::arg;

        using d1 = decompose_unary_build_t<A1>;
        using op2 = typename d1::op;
        using fa2 = typename d1::arg;
        static_assert(is_flat_v<fa1_inner> && is_flat_v<fa2>,
            "recursive_two_left_deep: flats required at the bottom of "
            "each unary chain.");

        using ph1i = flat_to_placeholder_t<fa1_inner>;
        using ph2  = flat_to_placeholder_t<fa2>;

        // Mirror of recursive_two_unary / recursive_two_right_deep:
        // s0 below has `Saved = std::tuple<ph2>` (the shallow side's
        // operand). Must be a Slot to satisfy fill_saved.
        static_assert(is_slot_v<ph2>,
            "recursive_two_left_deep: fa2 must be a Ref (Slot). "
            "Canonical<Seed> inners are not yet supported on the "
            "shallow side — hand-write a canonical_plan specialization.");

        // Mirror guard of recursive_two_right_deep — op1_outer must
        // not declare `has_unwrap_rule` because s0's combine pre-builds
        // op1_outer(r_op1_inner) and s1 dispatches AlgFor<op1_outer>
        // with prebuilt=true. See the right_deep static_assert for
        // the same rationale and remediation.
        static_assert(!rewrite::plan::has_unwrap_rule<op1_outer>::value,
            "recursive_two_left_deep: op1_outer must not declare "
            "`has_unwrap_rule`. Use Identity + CarrySaved in a hand-"
            "written canonical_plan spec for such shapes.");

        // s0: dispatch op1_inner(ph1_inner); save ph2 for later;
        //     combine builds op1_outer(Result=r_op1_inner); carry ph2.
        using s0 = pl::Stage<
            alg_tag_for<op1_inner>,
            ph1i,
            std::tuple<ph2>,
            op1_outer,
            pl::BuildArgs<pl::Result>,
            std::tuple<pl::SavedRef<0>>>;
        // s1: dispatch op1_outer on the pre-built node. combine
        //     Identity-forwards SavedRef<0>=ph2 raw, carrying
        //     r_op1_outer forward.
        using s1 = pl::Stage<
            alg_tag_for<op1_outer>,
            pl::Result,
            std::tuple<>,
            pl::Identity,
            pl::BuildArgs<pl::SavedRef<0>>,
            std::tuple<pl::Result>>;
        // s2: dispatch op2 on raw ph2. combine builds
        //     Op(SavedRef<0>=r_op1_outer, Result=r_op2).
        using s2 = pl::Stage<
            alg_tag_for<op2>,
            pl::Result,
            std::tuple<>,
            Op,
            pl::BuildArgs<pl::SavedRef<0>, pl::Result>>;
        using tail = pl::Tail<alg_tag_for<Op>, pl::Result, std::tuple<>>;
        using type = pl::Seq<s0, s1, s2, tail>;
    };

    // Fallback: selected when nf_count == 2 and neither side fits the
    // supported shapes above. Instantiates UnsupportedPlanShape to
    // surface a grep-friendly error template in the trace. A theory
    // can still land a hand-written `canonical_plan` specialization
    // to bypass the metaprogram entirely.
    struct recursive_two_unsupported {
        using type = rewrite::errors::UnsupportedPlanShape<
            exp::Build<Op, A0, A1>>;
    };

    // Pick the right two-non-flat form based on A0/A1 structure.
    // Lazy-evaluating helpers: `unary_inner_flat_v<B>` is false for any
    // B that's not a unary Build, so it never touches
    // `decompose_unary_build_t` on a non-matching type. Same for
    // `is_two_level_unary_v` — only specialized on the matching
    // Build<UOp, Build<UInnerOp, Flat>> pattern.
    template <class B> struct unary_inner_flat : std::false_type {};
    template <class UOp, class UA>
    struct unary_inner_flat<exp::Build<UOp, UA>>
        : std::bool_constant<is_flat_v<UA>> {};
    template <class B> inline static constexpr bool unary_inner_flat_v =
        unary_inner_flat<B>::value;

    // A two-level-unary Build is one whose inner arg is itself a unary
    // Build with a flat inner (exactly one extra level of nesting).
    template <class B> struct is_two_level_unary : std::false_type {};
    template <class UOp, class UInnerOp, class Flat>
    struct is_two_level_unary<exp::Build<UOp, exp::Build<UInnerOp, Flat>>>
        : std::bool_constant<is_flat_v<Flat>> {};
    template <class B> inline static constexpr bool is_two_level_unary_v =
        is_two_level_unary<B>::value;

    using recursive_two_dispatch = std::conditional_t<
        unary_inner_flat_v<A0> && unary_inner_flat_v<A1>,
            recursive_two_unary,
        std::conditional_t<
            unary_inner_flat_v<A0> && is_two_level_unary_v<A1>,
                recursive_two_right_deep,
        std::conditional_t<
            is_two_level_unary_v<A0> && unary_inner_flat_v<A1>,
                recursive_two_left_deep,
            recursive_two_unsupported>>>;

public:
    // Dispatch: all-flat / single-non-flat / two-non-flat (with
    // depth-aware sub-dispatch).
    using type = typename std::conditional_t<
        nf_count == 0, base,
        std::conditional_t<nf_count == 1, recursive_one, recursive_two_dispatch>
    >::type;
};

}  // namespace derive

// ---------- Raw action-tree forms (what ShapeOf_t receives) ----------

using RawAddLnLn =
    exp::Build<syntax::eml::Ln,
        exp::Build<syntax::eml::Mul, exp::Ref<0>, exp::Ref<1>>>;

using RawSubLnLn =
    exp::Build<syntax::eml::Ln,
        exp::Build<syntax::eml::Mul,
            exp::Ref<0>,
            exp::Build<syntax::eml::Recip, exp::Ref<1>>>>;

// RawRecipMul: action-tree for recip_mul rule. Exercises plan::Stage's
// CarrySaved extension — the derived plan threads r_a across the
// second Recip stage via Identity + CarrySaved<Result> to avoid the
// recip_recip auto-unwrap that would fire if combine pre-built a
// Recip node. canonical_plan below consumes derive::build_to_plan
// <RawRecipMul>::type; a static_assert just above verifies the
// derived shape.
using RawRecipMul =
    exp::Build<syntax::eml::Mul,
        exp::Build<syntax::eml::Recip, exp::Ref<0>>,
        exp::Build<syntax::eml::Recip, exp::Ref<1>>>;

using RawSubZeroLn =
    exp::Build<syntax::eml::Ln,
        exp::Build<syntax::eml::Recip, exp::Ref<0>>>;

// Raw action for sub_sub_zero_y_c rule (Sub(Sub(0, y), c) ->
// Sub(0, Add(y, c))). Derived Plan via the metaprogram below.
using RawSubSubZeroYC =
    exp::Build<syntax::eml::Sub,
        exp::Canonical<theory::eml::CanonRatZero>,
        exp::Build<syntax::eml::Add, exp::Ref<0>, exp::Ref<1>>>;

// ---------- Metaprogram verification ----------
//
// Verify derive::build_to_plan produces the expected plan::Seq shapes.
// The inline RHS type expressions are the "reference constants" — if
// the metaprogram regresses, the static_assert pinpoints which Raw's
// derivation diverged. PlanSubZeroLn was retired by deletion: its
// hand-spec used plan::Identity BuildOp (an optimization the
// metaprogram doesn't currently emit), and switching to the
// metaprogram's Ln-BuildOp form was runtime-equivalent.

// RawAddLnLn = Normalize<Build<Ln, Build<Mul, Ref<0>, Ref<1>>>>
// -> single Stage over Mul + Tail over Ln.
static_assert(std::is_same_v<
    typename derive::build_to_plan<RawAddLnLn>::type,
    pl::Seq<
        pl::Stage<syntax::eml::Mul,
                  exp::Build<syntax::eml::Mul, pl::Slot<0>, pl::Slot<1>>,
                  std::tuple<>,
                  syntax::eml::Ln,
                  pl::BuildArgs<pl::Result>>,
        pl::Tail<syntax::eml::Ln, pl::Result, std::tuple<>>>>,
    "derive::build_to_plan<RawAddLnLn> regressed");

// RawSubLnLn = Normalize<Build<Ln, Build<Mul, Ref<0>, Build<Recip, Ref<1>>>>>
// -> three-stage plan. Matches DESIGN §CPS example (lines 1440-1453).
static_assert(std::is_same_v<
    typename derive::build_to_plan<RawSubLnLn>::type,
    pl::Seq<
        pl::Stage<syntax::eml::Recip,
                  pl::Slot<1>,
                  std::tuple<pl::Slot<0>>,
                  syntax::eml::Mul,
                  pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,
        pl::Stage<syntax::eml::Mul,
                  pl::Result,
                  std::tuple<>,
                  syntax::eml::Ln,
                  pl::BuildArgs<pl::Result>>,
        pl::Tail<syntax::eml::Ln, pl::Result, std::tuple<>>>>,
    "derive::build_to_plan<RawSubLnLn> regressed");

// RawRecipMul = Normalize<Build<Mul, Build<Recip, Ref<0>>, Build<Recip, Ref<1>>>>
// -> Identity + CarrySaved form to avoid recip_recip auto-unwrap
// during the second AlgRecip stage. Only multi-non-flat-arg plan in
// EmlTheory.
static_assert(std::is_same_v<
    typename derive::build_to_plan<RawRecipMul>::type,
    pl::Seq<
        pl::Stage<syntax::eml::Recip,
                  pl::Slot<0>,
                  std::tuple<pl::Slot<1>>,
                  pl::Identity,
                  pl::BuildArgs<pl::SavedRef<0>>,
                  std::tuple<pl::Result>>,
        pl::Stage<syntax::eml::Recip,
                  pl::Result,
                  std::tuple<>,
                  syntax::eml::Mul,
                  pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,
        pl::Tail<syntax::eml::Mul, pl::Result, std::tuple<>>>>,
    "derive::build_to_plan<RawRecipMul> regressed");

// ---------- Synthetic "right-deep" and "left-deep" verification ----------
//
// Proves the new recursive_two_right_deep / recursive_two_left_deep
// branches generate the expected 4-entry plans. No EML rule hits these
// today; the static_asserts fail at build-time if the extension
// regresses, which keeps the metaprogram honest.
//
// Shape: Mul(Recip(x), Ln(Exp(y))) — right inner arg is Build<Ln, Build<Exp, y>>.
using SyntheticRightDeep =
    exp::Build<syntax::eml::Mul,
        exp::Build<syntax::eml::Recip, exp::Ref<0>>,
        exp::Build<syntax::eml::Ln, exp::Build<syntax::eml::Exp, exp::Ref<1>>>>;

static_assert(std::is_same_v<
    typename derive::build_to_plan<SyntheticRightDeep>::type,
    pl::Seq<
        pl::Stage<syntax::eml::Recip, pl::Slot<0>, std::tuple<pl::Slot<1>>,
                  pl::Identity,
                  pl::BuildArgs<pl::SavedRef<0>>,
                  std::tuple<pl::Result>>,
        pl::Stage<syntax::eml::Exp, pl::Result, std::tuple<>,
                  syntax::eml::Ln,
                  pl::BuildArgs<pl::Result>,
                  std::tuple<pl::SavedRef<0>>>,
        pl::Stage<syntax::eml::Ln, pl::Result, std::tuple<>,
                  syntax::eml::Mul,
                  pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,
        pl::Tail<syntax::eml::Mul, pl::Result, std::tuple<>>>>,
    "derive::build_to_plan<SyntheticRightDeep> regressed");

// Shape: Mul(Ln(Exp(x)), Recip(y)) — mirror of the above.
using SyntheticLeftDeep =
    exp::Build<syntax::eml::Mul,
        exp::Build<syntax::eml::Ln, exp::Build<syntax::eml::Exp, exp::Ref<0>>>,
        exp::Build<syntax::eml::Recip, exp::Ref<1>>>;

static_assert(std::is_same_v<
    typename derive::build_to_plan<SyntheticLeftDeep>::type,
    pl::Seq<
        pl::Stage<syntax::eml::Exp, pl::Slot<0>, std::tuple<pl::Slot<1>>,
                  syntax::eml::Ln,
                  pl::BuildArgs<pl::Result>,
                  std::tuple<pl::SavedRef<0>>>,
        pl::Stage<syntax::eml::Ln, pl::Result, std::tuple<>,
                  pl::Identity,
                  pl::BuildArgs<pl::SavedRef<0>>,
                  std::tuple<pl::Result>>,
        pl::Stage<syntax::eml::Recip, pl::Result, std::tuple<>,
                  syntax::eml::Mul,
                  pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,
        pl::Tail<syntax::eml::Mul, pl::Result, std::tuple<>>>>,
    "derive::build_to_plan<SyntheticLeftDeep> regressed");

// Shape: Mul(Ln(Exp(x)), Ln(Exp(y))) — both sides deep. Must resolve
// to UnsupportedPlanShape.
using SyntheticBothDeep =
    exp::Build<syntax::eml::Mul,
        exp::Build<syntax::eml::Ln, exp::Build<syntax::eml::Exp, exp::Ref<0>>>,
        exp::Build<syntax::eml::Ln, exp::Build<syntax::eml::Exp, exp::Ref<1>>>>;

static_assert(std::is_same_v<
    typename derive::build_to_plan<SyntheticBothDeep>::type,
    rewrite::errors::UnsupportedPlanShape<SyntheticBothDeep>>,
    "derive::build_to_plan<SyntheticBothDeep> should route to "
    "UnsupportedPlanShape — both-sides-deep is not supported.");

}  // namespace backend::gpu::eml

// ---------- canonical_plan specializations (in rewrite:: per DESIGN) ----------
//
// Every canonical_plan routes through derive::build_to_plan. The
// metaprogram handles all non-flat-action shapes EmlTheory uses today
// (single-non-flat unary/binary, and the multi-non-flat-arg
// Identity + CarrySaved form for RawRecipMul).

namespace rewrite {

template <>
struct canonical_plan<backend::gpu::eml::RawAddLnLn> {
    using type = typename backend::gpu::eml::derive::build_to_plan<
        backend::gpu::eml::RawAddLnLn>::type;
};

template <>
struct canonical_plan<backend::gpu::eml::RawSubLnLn> {
    using type = typename backend::gpu::eml::derive::build_to_plan<
        backend::gpu::eml::RawSubLnLn>::type;
};

template <>
struct canonical_plan<backend::gpu::eml::RawRecipMul> {
    using type = typename backend::gpu::eml::derive::build_to_plan<
        backend::gpu::eml::RawRecipMul>::type;
};

// PlanSubZeroLn: metaprogram derives with Ln as BuildOp (inner Stage
// interns Ln(r_recip); Tail<AlgLn> then decodes). The hand-specified
// PlanSubZeroLn uses plan::Identity BuildOp as an optimization
// (forwards r_recip raw — skips the intern). Both are semantically
// equivalent at runtime; K=17 hit counts confirm. Using the derived
// form keeps the theory metaprogram-complete.
template <>
struct canonical_plan<backend::gpu::eml::RawSubZeroLn> {
    using type = typename backend::gpu::eml::derive::build_to_plan<
        backend::gpu::eml::RawSubZeroLn>::type;
};

// sub_sub_zero_y_c: derived via the metaprogram. Outer Sub with
// Canonical<CanonRatZero> at pos 0 and Build<Add, ...> at pos 1 → Stage
// for the Add (with the Canonical passed through as a direct BArg, no
// save) + Tail for the outer Sub.
template <>
struct canonical_plan<backend::gpu::eml::RawSubSubZeroYC> {
    using type = typename backend::gpu::eml::derive::build_to_plan<
        backend::gpu::eml::RawSubSubZeroYC>::type;
};

}  // namespace rewrite

namespace backend::gpu::eml {

using SupportedShapes = std::tuple<
    rewrite::shapes::PureReturn,

    rewrite::shapes::ReturnCompute<rewrite::computes::RatAdd_<syntax::eml::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatSub_<syntax::eml::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatMul_<syntax::eml::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatNeg_<syntax::eml::Rat>>,

    rewrite::shapes::TailInto<syntax::eml::Mul>,
    rewrite::shapes::TailInto<syntax::eml::Sub>,
    rewrite::shapes::TailInto<syntax::eml::Add>,
    rewrite::shapes::TailInto<syntax::eml::Ln>,
    rewrite::shapes::TailInto<syntax::eml::Exp>,
    rewrite::shapes::TailInto<syntax::eml::Recip>,

    rewrite::shapes::CallTree<
        typename derive::build_to_plan<RawSubLnLn>::type>,
    rewrite::shapes::CallTree<
        typename derive::build_to_plan<RawAddLnLn>::type>,
    rewrite::shapes::CallTree<
        typename derive::build_to_plan<RawRecipMul>::type>,
    rewrite::shapes::CallTree<
        typename derive::build_to_plan<RawSubZeroLn>::type>,
    rewrite::shapes::CallTree<
        typename derive::build_to_plan<RawSubSubZeroYC>::type>
>;

// ---------- Kont registry ----------
//
// With the hand-coded Cases retired (#35), all Konts are synthesized
// TreeKont instances enumerated from the theory's CallTree plans.
// `AllKonts` is just `SynthesizedKonts` — no more prefix of
// hand-coded entries.

using AllKonts =
    typename backend::gpu::CollectKontsFromShapes<SupportedShapes>::type;

template <class K>
inline constexpr uint8_t all_kont_index_v =
    backend::gpu::index_of_v<K, AllKonts>;

static_assert(std::tuple_size_v<AllKonts> <= 256,
              "AllKonts registry exceeds uint8_t index range; widen Decision::cont");

// KontDispatch is defined in handlers.cuh (where Decision + SavedFrame
// are in scope via rewrite_logic.cuh). That file consumes AllKonts
// directly.

}  // namespace backend::gpu::eml
