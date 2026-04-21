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
#include "../../../rewrite/plan_derive.cuh"  // rewrite::plan::derive::build_to_plan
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
// Recip node. canonical_plan below consumes rewrite::plan::derive::build_to_plan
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
// Verify rewrite::plan::derive::build_to_plan produces the expected plan::Seq shapes.
// The inline RHS type expressions are the "reference constants" — if
// the metaprogram regresses, the static_assert pinpoints which Raw's
// derivation diverged. PlanSubZeroLn was retired by deletion: its
// hand-spec used plan::Identity BuildOp (an optimization the
// metaprogram doesn't currently emit), and switching to the
// metaprogram's Ln-BuildOp form was runtime-equivalent.

// RawAddLnLn = Normalize<Build<Ln, Build<Mul, Ref<0>, Ref<1>>>>
// -> single Stage over Mul + Tail over Ln.
static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<RawAddLnLn>::type,
    pl::Seq<
        pl::Stage<syntax::eml::Mul,
                  exp::Build<syntax::eml::Mul, pl::Slot<0>, pl::Slot<1>>,
                  std::tuple<>,
                  syntax::eml::Ln,
                  pl::BuildArgs<pl::Result>>,
        pl::Tail<syntax::eml::Ln, pl::Result, std::tuple<>>>>,
    "rewrite::plan::derive::build_to_plan<RawAddLnLn> regressed");

// RawSubLnLn = Normalize<Build<Ln, Build<Mul, Ref<0>, Build<Recip, Ref<1>>>>>
// -> three-stage plan. Matches DESIGN §CPS example (lines 1440-1453).
static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<RawSubLnLn>::type,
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
    "rewrite::plan::derive::build_to_plan<RawSubLnLn> regressed");

// RawRecipMul = Normalize<Build<Mul, Build<Recip, Ref<0>>, Build<Recip, Ref<1>>>>
// -> Identity + CarrySaved form to avoid recip_recip auto-unwrap
// during the second AlgRecip stage. Only multi-non-flat-arg plan in
// EmlTheory.
static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<RawRecipMul>::type,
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
    "rewrite::plan::derive::build_to_plan<RawRecipMul> regressed");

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
    typename rewrite::plan::derive::build_to_plan<SyntheticRightDeep>::type,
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
    "rewrite::plan::derive::build_to_plan<SyntheticRightDeep> regressed");

// Shape: Mul(Ln(Exp(x)), Recip(y)) — mirror of the above.
using SyntheticLeftDeep =
    exp::Build<syntax::eml::Mul,
        exp::Build<syntax::eml::Ln, exp::Build<syntax::eml::Exp, exp::Ref<0>>>,
        exp::Build<syntax::eml::Recip, exp::Ref<1>>>;

static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<SyntheticLeftDeep>::type,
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
    "rewrite::plan::derive::build_to_plan<SyntheticLeftDeep> regressed");

// Shape: Mul(Ln(Exp(x)), Ln(Exp(y))) — both sides deep. Must resolve
// to UnsupportedPlanShape.
using SyntheticBothDeep =
    exp::Build<syntax::eml::Mul,
        exp::Build<syntax::eml::Ln, exp::Build<syntax::eml::Exp, exp::Ref<0>>>,
        exp::Build<syntax::eml::Ln, exp::Build<syntax::eml::Exp, exp::Ref<1>>>>;

static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<SyntheticBothDeep>::type,
    rewrite::errors::UnsupportedPlanShape<SyntheticBothDeep>>,
    "rewrite::plan::derive::build_to_plan<SyntheticBothDeep> should route to "
    "UnsupportedPlanShape — both-sides-deep is not supported.");

}  // namespace backend::gpu::eml

// ---------- canonical_plan specializations (in rewrite:: per DESIGN) ----------
//
// Every canonical_plan routes through rewrite::plan::derive::build_to_plan. The
// metaprogram handles all non-flat-action shapes EmlTheory uses today
// (single-non-flat unary/binary, and the multi-non-flat-arg
// Identity + CarrySaved form for RawRecipMul).

namespace rewrite {

template <>
struct canonical_plan<backend::gpu::eml::RawAddLnLn> {
    using type = typename rewrite::plan::derive::build_to_plan<
        backend::gpu::eml::RawAddLnLn>::type;
};

template <>
struct canonical_plan<backend::gpu::eml::RawSubLnLn> {
    using type = typename rewrite::plan::derive::build_to_plan<
        backend::gpu::eml::RawSubLnLn>::type;
};

template <>
struct canonical_plan<backend::gpu::eml::RawRecipMul> {
    using type = typename rewrite::plan::derive::build_to_plan<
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
    using type = typename rewrite::plan::derive::build_to_plan<
        backend::gpu::eml::RawSubZeroLn>::type;
};

// sub_sub_zero_y_c: derived via the metaprogram. Outer Sub with
// Canonical<CanonRatZero> at pos 0 and Build<Add, ...> at pos 1 → Stage
// for the Add (with the Canonical passed through as a direct BArg, no
// save) + Tail for the outer Sub.
template <>
struct canonical_plan<backend::gpu::eml::RawSubSubZeroYC> {
    using type = typename rewrite::plan::derive::build_to_plan<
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
        typename rewrite::plan::derive::build_to_plan<RawSubLnLn>::type>,
    rewrite::shapes::CallTree<
        typename rewrite::plan::derive::build_to_plan<RawAddLnLn>::type>,
    rewrite::shapes::CallTree<
        typename rewrite::plan::derive::build_to_plan<RawRecipMul>::type>,
    rewrite::shapes::CallTree<
        typename rewrite::plan::derive::build_to_plan<RawSubZeroLn>::type>,
    rewrite::shapes::CallTree<
        typename rewrite::plan::derive::build_to_plan<RawSubSubZeroYC>::type>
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
