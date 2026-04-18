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
#include "../../../syntax/eml/kinds.cuh"
#include "../../../theory/eml/seeds.cuh"
#include "../konts.cuh"
#include "rewrite_logic.cuh"
#include "alg.cuh"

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
private:
    using rest = typename saved_slots_impl<K, I + 1, T...>::type;
    static constexpr bool is_nonflat_at_K = (I == K);
    static constexpr bool is_ref = is_flat_v<H> && !std::is_same_v<H, void> &&
        [] { return true; }(); // always true for flat, just for clarity
public:
    using type = std::conditional_t<
        is_nonflat_at_K,
        rest,                                  // skip non-flat arg
        std::conditional_t<
            /* Ref<N>? only Ref is saved */
            false,  // placeholder — overridden below
            rest,
            rest>>;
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

    // Two non-flat args, both `Build<UnaryInner, FlatArg>`. Emits the
    // Identity + CarrySaved form per DESIGN PlanRecipMul. The
    // structure is:
    //   s0: CALL AlgFor<InnerOp1>(ph(FlatArg1)). Save (ph(FlatArg2),).
    //       combine forwards SavedRef<0>=ph(FlatArg2) raw (Identity).
    //       CarrySaved=(Result,) — next frame.slots[0] = r_inner1.
    //   s1: HeadExpr=Result. CALL AlgFor<InnerOp2>(raw ph(FlatArg2)).
    //       combine builds OuterOp(SavedRef<0>=r_inner1, Result=r_inner2).
    //   Tail: AlgFor<Op> on the combined OuterOp node.
    //
    // Static asserts below gate: both A0, A1 must be unary Build with
    // a Ref flat arg (saveable as Slot).
    struct recursive_two_unary {
        // Decompose A0 = Build<UnaryOp1, FA1>, A1 = Build<UnaryOp2, FA2>.
        template <class B> struct decompose_unary_build;
        template <class UOp, class UA>
        struct decompose_unary_build<exp::Build<UOp, UA>> {
            using op = UOp;
            using arg = UA;
        };

        using d0 = decompose_unary_build<A0>;
        using d1 = decompose_unary_build<A1>;

        using op1 = typename d0::op;
        using op2 = typename d1::op;
        using fa1 = typename d0::arg;
        using fa2 = typename d1::arg;

        static_assert(is_flat_v<fa1> && is_flat_v<fa2>,
            "build_to_plan two-non-flat form requires both inner args "
            "be flat (Ref<N> or Canonical<S>)");

        using ph1 = flat_to_placeholder_t<fa1>;
        using ph2 = flat_to_placeholder_t<fa2>;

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

public:
    // Dispatch: all-flat / single-non-flat / two-non-flat-unary.
    using type = typename std::conditional_t<
        nf_count == 0, base,
        std::conditional_t<nf_count == 1, recursive_one, recursive_two_unary>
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

// RawRecipMul + PlanRecipMul retained as a DEMONSTRATION of the
// plan::Stage CarrySaved extension, but not wired into SupportedShapes
// because the corresponding theory rule (`recip_mul`) is disabled.
// See theory/eml/theory.cuh for the gap investigation.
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

// ---------- Canonical plan::Seq forms ----------

// PlanAddLnLn: Rule Add(Ln a, Ln b) -> Ln(Mul(a, b)).
// Mul's args are both flat → single Stage<AlgMul, ...> + Tail<AlgLn, ...>.
using PlanAddLnLn = pl::Seq<
    pl::Stage<AlgMul,
              exp::Build<syntax::eml::Mul, pl::Slot<0>, pl::Slot<1>>,
              std::tuple<>,
              syntax::eml::Ln,
              pl::BuildArgs<pl::Result>>,
    pl::Tail<AlgLn, pl::Result, std::tuple<>>
>;

// PlanSubLnLn: Rule Sub(Ln a, Ln b) -> Ln(Mul(a, Recip(b))).
// Three nested Normalize levels → three stages. Matches the DESIGN
// example at lines 1440-1453.
using PlanSubLnLn = pl::Seq<
    pl::Stage<AlgRecip,
              pl::Slot<1>,
              std::tuple<pl::Slot<0>>,
              syntax::eml::Mul,
              pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,
    pl::Stage<AlgMul,
              pl::Result,
              std::tuple<>,
              syntax::eml::Ln,
              pl::BuildArgs<pl::Result>>,
    pl::Tail<AlgLn, pl::Result, std::tuple<>>
>;

// PlanRecipMul: Rule Recip(Mul a b) -> Mul(Recip a)(Recip b).
// Outer Mul has two non-flat args. We use DESIGN's CPS with:
//   1. The CarrySaved stage field (6th template param) to thread r_a
//      across the second AlgRecip stage.
//   2. The Identity BuildOp to forward `b` raw from s0 to s1 (no
//      intermediate `Recip(b)` intern). Without Identity, s0's
//      combine would produce Recip(b); s1's AlgRecip on that would
//      trigger the `recip_recip` rule → return b (NOT Recip(b)),
//      yielding r_b = b and a wrong final expression. With Identity
//      forwarding, s1's AlgRecip sees raw `b` and correctly
//      simplifies to Recip(b).
// Stages:
//   s0: CALL AlgRecip(Slot<0>=a). Save Slot<1>=b. combine forwards
//       SavedRef<0>=b raw (Identity). CarrySaved=<Result> stashes
//       r_a into new_frame.slots[0].
//   s1: HeadExpr=Result (=raw b). AlgRecip simplifies → r_b.
//       combine builds Mul(SavedRef<0>=r_a, Result=r_b) interned.
//   Tail: AlgMul decodes the Mul node and simplifies.
using PlanRecipMul = pl::Seq<
    pl::Stage<AlgRecip,
              pl::Slot<0>,
              std::tuple<pl::Slot<1>>,
              pl::Identity,
              pl::BuildArgs<pl::SavedRef<0>>,
              std::tuple<pl::Result>>,
    pl::Stage<AlgRecip,
              pl::Result,
              std::tuple<>,
              syntax::eml::Mul,
              pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,
    pl::Tail<AlgMul, pl::Result, std::tuple<>>
>;

// PlanSubZeroLn: Rule Sub(0, Ln a) -> Ln(Recip a). Migrates the
// hand-coded SubCase<Rat 0, Ln> path into a declarative framework
// rule.
//   s0: CALL AlgRecip(Slot<0>=a) → r_a. combine forwards r_a raw
//       (Identity) so Tail's AlgLn sees it directly.
//   Tail: AlgLn simplifies sym_ln(r_a) — if r_a has kind Recip,
//         LnCase<Recip> interns Ln(Recip(a)); if r_a is Exp-shaped,
//         LnCase<Exp> unwraps; etc.
using PlanSubZeroLn = pl::Seq<
    pl::Stage<AlgRecip,
              pl::Slot<0>,
              std::tuple<>,
              pl::Identity,
              pl::BuildArgs<pl::Result>>,
    pl::Tail<AlgLn, pl::Result, std::tuple<>>
>;

// ---------- Metaprogram verification ----------
//
// Verify derive::build_to_plan produces the hand-specialized plans.
// Note: PlanSubZeroLn uses plan::Identity as BuildOp (an optimization
// that forwards raw without interning); the metaprogram emits the
// outer Op (Ln) as BuildOp. Both are semantically equivalent at
// runtime — the Tail<AlgLn> decodes either form. So the derived
// plan for SubZeroLn differs structurally but behaves identically.
using DerivedAddLnLn =
    typename derive::build_to_plan<RawAddLnLn>::type;
using DerivedSubLnLn =
    typename derive::build_to_plan<RawSubLnLn>::type;
using DerivedRecipMul =
    typename derive::build_to_plan<RawRecipMul>::type;

static_assert(std::is_same_v<DerivedAddLnLn, PlanAddLnLn>,
    "derive::build_to_plan<RawAddLnLn> does not match hand-specialized PlanAddLnLn");
static_assert(std::is_same_v<DerivedSubLnLn, PlanSubLnLn>,
    "derive::build_to_plan<RawSubLnLn> does not match hand-specialized PlanSubLnLn");
static_assert(std::is_same_v<DerivedRecipMul, PlanRecipMul>,
    "derive::build_to_plan<RawRecipMul> does not match hand-specialized PlanRecipMul");

}  // namespace backend::gpu::eml

// ---------- canonical_plan specializations (in rewrite:: per DESIGN) ----------
//
// AddLnLn / SubLnLn derive via `derive::build_to_plan`. PlanSubZeroLn
// and PlanRecipMul remain hand-specified: the former uses plan::Identity
// as BuildOp (an optimization the metaprogram doesn't currently emit);
// the latter uses both Identity and CarrySaved (multi-non-flat-arg
// handling the metaprogram explicitly static_asserts against).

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

template <>
struct canonical_plan<backend::gpu::eml::RawSubZeroLn> {
    using type = backend::gpu::eml::PlanSubZeroLn;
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

    rewrite::shapes::ReturnCompute<rewrite::computes::RatAdd>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatSub>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatMul>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatNeg>,

    rewrite::shapes::TailInto<syntax::eml::Mul>,
    rewrite::shapes::TailInto<syntax::eml::Sub>,
    rewrite::shapes::TailInto<syntax::eml::Add>,
    rewrite::shapes::TailInto<syntax::eml::Ln>,
    rewrite::shapes::TailInto<syntax::eml::Exp>,
    rewrite::shapes::TailInto<syntax::eml::Recip>,

    rewrite::shapes::CallTree<PlanSubLnLn>,
    rewrite::shapes::CallTree<PlanAddLnLn>,
    rewrite::shapes::CallTree<PlanRecipMul>,
    rewrite::shapes::CallTree<PlanSubZeroLn>,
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

// Generic KontDispatch over the unified tuple. Invokes
// `K::handle<Decision, SavedFrame, AllKonts>(s, result, frame)` via
// the generic trampoline.
struct KontDispatch {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, uint8_t idx,
                        syntax::eml::Expr result, const SavedFrame& frame) {
        return backend::gpu::detail::kont_dispatch_impl<
            0, AllKonts, Decision, SavedFrame>::run(s, idx, result, frame);
    }
};

}  // namespace backend::gpu::eml
