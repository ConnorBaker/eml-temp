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

}  // namespace backend::gpu::eml

// ---------- canonical_plan specializations (in rewrite:: per DESIGN) ----------

namespace rewrite {

template <>
struct canonical_plan<backend::gpu::eml::RawAddLnLn> {
    using type = backend::gpu::eml::PlanAddLnLn;
};

template <>
struct canonical_plan<backend::gpu::eml::RawSubLnLn> {
    using type = backend::gpu::eml::PlanSubLnLn;
};

template <>
struct canonical_plan<backend::gpu::eml::RawRecipMul> {
    using type = backend::gpu::eml::PlanRecipMul;
};

template <>
struct canonical_plan<backend::gpu::eml::RawSubZeroLn> {
    using type = backend::gpu::eml::PlanSubZeroLn;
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
    rewrite::shapes::CallTree<PlanSubZeroLn>
>;

// ---------- Unified Kont registry ----------
//
// `Konts` (declared in rewrite_logic.cuh) holds the hand-coded Kont
// types the residual Cases use. `SynthesizedKonts` holds TreeKont
// instances enumerated from the theory's CallTree plans.
// `AllKonts` concatenates them for the runtime kont-dispatch, putting
// hand-coded Konts at the low indices so `kont_index_v<K>` defined
// against Konts (hand-coded) and `all_kont_index_v<K>` defined
// against AllKonts agree for hand-coded K.

using SynthesizedKonts =
    typename backend::gpu::CollectKontsFromShapes<SupportedShapes>::type;

using AllKonts = decltype(std::tuple_cat(
    std::declval<Konts>(),
    std::declval<SynthesizedKonts>()));

template <class K>
inline constexpr uint8_t all_kont_index_v =
    backend::gpu::index_of_v<K, AllKonts>;

static_assert(std::tuple_size_v<AllKonts> <= 256,
              "AllKonts registry exceeds uint8_t index range; widen Decision::cont");

// The hand-coded `kont_index_v` in rewrite_logic.cuh is defined against
// `Konts` (a prefix of AllKonts). For hand-coded K, both agree.

// Generic KontDispatch over the unified tuple. Replaces the per-basis
// hand-coded KontDispatch; invokes `K::handle<Decision, SavedFrame,
// AllKonts>(s, result, frame)` via the generic trampoline.
struct KontDispatch {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(State* s, uint8_t idx, syntax::eml::Expr result,
                        const SavedFrame& frame) {
        return backend::gpu::detail::kont_dispatch_impl<
            0, AllKonts, Decision, SavedFrame>::run(s, idx, result, frame);
    }
};

}  // namespace backend::gpu::eml
