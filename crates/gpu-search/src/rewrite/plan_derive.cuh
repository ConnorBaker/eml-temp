#pragma once

// rewrite::plan::derive  — basis-neutral plan-derivation metaprogram.
// Takes a raw action tree (expr::Build<Op, Args...>) and emits a
// canonical `plan::Seq<Stage..., Tail>` via structural recursion.
// Moved out of backend/gpu/eml/supported_shapes.cuh — the logic is
// pure library-level: it walks Ref/Canonical/Build nodes and
// substitutes Slot/SavedRef/Result placeholders, with no dependency
// on any basis's Expr, State, or Alg registry. With Alg tags
// collapsed to syntax Kinds (per backend/gpu/{eml,tt}/alg.cuh), the
// metaprogram references only `Op` — the syntax Kind of each Build
// node.
//
// Per-basis consumers (e.g., backend/gpu/eml/supported_shapes.cuh)
// write:
//   template <>
//   struct rewrite::canonical_plan<MyRawBuild> {
//       using type = typename rewrite::plan::derive::build_to_plan<
//           MyRawBuild>::type;
//   };
// and pin the derived shape with static_asserts. The RawBuild typedefs
// and static_assert pins stay basis-specific.
//
// Algorithm (mirroring DESIGN.md §"CPS transform: Plan and Stage"):
//   Base case (all Args flat): emit a single Tail.
//   Recursive case (one non-flat arg at position K): recurse on
//     Args[K], splice in a Stage that saves flat args and posts
//     BuildOp = outer Op, BArgs reflecting each outer position.
//   Two-non-flat case: sub-dispatch on whether each deep side is a
//     single unary Build (flat inner) or a two-level-unary Build
//     (unary Build containing a flat-inner unary Build). Deeper
//     nesting falls through to UnsupportedPlanShape<Build>.

#include <tuple>
#include <type_traits>

#include "errors.cuh"
#include "expr.cuh"
#include "plan.cuh"

namespace rewrite::plan::derive {

namespace exp = rewrite::expr;
namespace pl  = rewrite::plan;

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

template <size_t K, size_t I, int N, class... T>
struct saved_slots_impl<K, I, exp::Ref<N>, T...> {
    using rest = typename saved_slots_impl<K, I + 1, T...>::type;
    using type = std::conditional_t<I == K,
        rest,
        decltype(std::tuple_cat(
            std::declval<std::tuple<pl::Slot<N>>>(),
            std::declval<rest>()))>;
};
template <size_t K, size_t I, class S, class... T>
struct saved_slots_impl<K, I, exp::Canonical<S>, T...> {
    using rest = typename saved_slots_impl<K, I + 1, T...>::type;
    using type = rest;
};
template <size_t K, size_t I, class BOp, class... BArgs, class... T>
struct saved_slots_impl<K, I, exp::Build<BOp, BArgs...>, T...> {
    using rest = typename saved_slots_impl<K, I + 1, T...>::type;
    using type = rest;
};

template <size_t K, class... Args>
using saved_slots_t = typename saved_slots_impl<K, 0, Args...>::type;

// ---- Count flat Ref args in positions [0, P) ----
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
template <class Seq_> struct seq_as_tuple;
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

    struct base {
        using head = typename base_head_expr<Op, A0>::type;
        using type = pl::Seq<pl::Tail<Op, head, std::tuple<>>>;
    };

    struct recursive {
        using inner_plan = typename build_to_plan<A0>::type;
        using inner_tup  = typename seq_as_tuple<inner_plan>::type;
        using inner_tail = typename last_of<inner_tup>::type;
        using inner_stages_tup = typename init_of<inner_tup>::type;

        using new_saved = std::tuple<>;
        using new_bargs = pl::BuildArgs<pl::Result>;

        template <class T> struct extract;
        template <class A, class H, class S>
        struct extract<pl::Tail<A, H, S>> {
            using new_stage = pl::Stage<A, H, new_saved, Op, new_bargs>;
        };
        using new_stage = typename extract<inner_tail>::new_stage;
        using new_tail  = pl::Tail<Op, pl::Result, std::tuple<>>;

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

    struct base {
        using head = typename base_head_expr<Op, A0, A1>::type;
        using type = pl::Seq<pl::Tail<Op, head, std::tuple<>>>;
    };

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
        using new_tail  = pl::Tail<Op, pl::Result, std::tuple<>>;

        using type = typename tuple_as_seq<
            decltype(std::tuple_cat(
                std::declval<inner_stages_tup>(),
                std::declval<std::tuple<new_stage, new_tail>>()))>::type;
    };

    // Two non-flat args — see supported_shapes.cuh's (now retired)
    // version for the shape-taxonomy commentary. Summary:
    //   both flat-inner   → 3-entry plan (s0 · s1 · Tail)
    //   right one-deeper  → 4-entry plan
    //   left  one-deeper  → 4-entry mirror
    //   both deeper / 3+  → UnsupportedPlanShape<Build>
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

        static_assert(is_slot_v<ph2>,
            "recursive_two_unary: fa2 must be a Ref (Slot). Canonical "
            "inners unsupported in Saved tuples — hand-write a "
            "canonical_plan specialization if needed.");

        using s0 = pl::Stage<
            op1,
            ph1,
            std::tuple<ph2>,
            pl::Identity,
            pl::BuildArgs<pl::SavedRef<0>>,
            std::tuple<pl::Result>>;
        using s1 = pl::Stage<
            op2,
            pl::Result,
            std::tuple<>,
            Op,
            pl::BuildArgs<pl::SavedRef<0>, pl::Result>>;
        using tail = pl::Tail<Op, pl::Result, std::tuple<>>;
        using type = pl::Seq<s0, s1, tail>;
    };

    struct recursive_two_right_deep {
        using d0 = decompose_unary_build_t<A0>;
        using op1 = typename d0::op;
        using fa1 = typename d0::arg;

        using d1 = decompose_unary_build_t<A1>;
        using op2_outer = typename d1::op;
        using inner_of_a1 = typename d1::arg;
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

        static_assert(is_slot_v<ph2i>,
            "recursive_two_right_deep: fa2_inner must be a Ref (Slot). "
            "Canonical inners unsupported — hand-write a canonical_plan.");

        static_assert(!rewrite::plan::has_unwrap_rule<op2_outer>::value,
            "recursive_two_right_deep: op2_outer must not declare "
            "`has_unwrap_rule` — pre-building its node would trigger "
            "the unwrap rule and strip a level. Use Identity + "
            "CarrySaved in a hand-written canonical_plan spec.");

        using s0 = pl::Stage<
            op1,
            ph1,
            std::tuple<ph2i>,
            pl::Identity,
            pl::BuildArgs<pl::SavedRef<0>>,
            std::tuple<pl::Result>>;
        using s1 = pl::Stage<
            op2_inner,
            pl::Result,
            std::tuple<>,
            op2_outer,
            pl::BuildArgs<pl::Result>,
            std::tuple<pl::SavedRef<0>>>;
        using s2 = pl::Stage<
            op2_outer,
            pl::Result,
            std::tuple<>,
            Op,
            pl::BuildArgs<pl::SavedRef<0>, pl::Result>>;
        using tail = pl::Tail<Op, pl::Result, std::tuple<>>;
        using type = pl::Seq<s0, s1, s2, tail>;
    };

    struct recursive_two_left_deep {
        using d0 = decompose_unary_build_t<A0>;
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

        static_assert(is_slot_v<ph2>,
            "recursive_two_left_deep: fa2 must be a Ref (Slot). "
            "Canonical inners unsupported.");

        static_assert(!rewrite::plan::has_unwrap_rule<op1_outer>::value,
            "recursive_two_left_deep: op1_outer must not declare "
            "`has_unwrap_rule`. Use Identity + CarrySaved in a hand-"
            "written canonical_plan spec.");

        using s0 = pl::Stage<
            op1_inner,
            ph1i,
            std::tuple<ph2>,
            op1_outer,
            pl::BuildArgs<pl::Result>,
            std::tuple<pl::SavedRef<0>>>;
        using s1 = pl::Stage<
            op1_outer,
            pl::Result,
            std::tuple<>,
            pl::Identity,
            pl::BuildArgs<pl::SavedRef<0>>,
            std::tuple<pl::Result>>;
        using s2 = pl::Stage<
            op2,
            pl::Result,
            std::tuple<>,
            Op,
            pl::BuildArgs<pl::SavedRef<0>, pl::Result>>;
        using tail = pl::Tail<Op, pl::Result, std::tuple<>>;
        using type = pl::Seq<s0, s1, s2, tail>;
    };

    struct recursive_two_unsupported {
        using type = rewrite::errors::UnsupportedPlanShape<
            exp::Build<Op, A0, A1>>;
    };

    template <class B> struct unary_inner_flat : std::false_type {};
    template <class UOp, class UA>
    struct unary_inner_flat<exp::Build<UOp, UA>>
        : std::bool_constant<is_flat_v<UA>> {};
    template <class B> inline static constexpr bool unary_inner_flat_v =
        unary_inner_flat<B>::value;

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
    using type = typename std::conditional_t<
        nf_count == 0, base,
        std::conditional_t<nf_count == 1, recursive_one, recursive_two_dispatch>
    >::type;
};

}  // namespace rewrite::plan::derive
