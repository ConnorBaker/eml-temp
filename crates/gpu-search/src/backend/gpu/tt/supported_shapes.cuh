#pragma once

// backend::gpu::tt — TT shape whitelist, canonical_plan specializations,
// and synthesized continuation registry.
//
// This is the TT counterpart of backend/gpu/eml/supported_shapes.cuh.
// It names only the basis-specific syntax kinds / seeds; the plan
// derivation itself is the shared rewrite::plan::derive::build_to_plan
// metaprogram.

#include <tuple>
#include <type_traits>

#include "../../../rewrite/action.cuh"
#include "../../../rewrite/computes.cuh"
#include "../../../rewrite/expr.cuh"
#include "../../../rewrite/plan.cuh"
#include "../../../rewrite/plan_derive.cuh"
#include "../../../rewrite/shape.cuh"
#include "../../../syntax/tt/kinds.cuh"
#include "../../../theory/tt/seeds.cuh"
#include "../konts.cuh"
#include "alg.cuh"

namespace backend::gpu::tt {

namespace pl  = rewrite::plan;
namespace exp = rewrite::expr;

// ---------- Raw action-tree forms ----------

using RawAddLnLn =
    exp::Build<syntax::tt::Ln,
        exp::Build<syntax::tt::Mul, exp::Ref<0>, exp::Ref<1>>>;

using RawSubLnLn =
    exp::Build<syntax::tt::Ln,
        exp::Build<syntax::tt::Mul,
            exp::Ref<0>,
            exp::Build<syntax::tt::Recip, exp::Ref<1>>>>;

using RawRecipMul =
    exp::Build<syntax::tt::Mul,
        exp::Build<syntax::tt::Recip, exp::Ref<0>>,
        exp::Build<syntax::tt::Recip, exp::Ref<1>>>;

using RawSubZeroLn =
    exp::Build<syntax::tt::Ln,
        exp::Build<syntax::tt::Recip, exp::Ref<0>>>;

using RawSubSubZeroYC =
    exp::Build<syntax::tt::Sub,
        exp::Canonical<theory::tt::CanonRatZero>,
        exp::Build<syntax::tt::Add, exp::Ref<0>, exp::Ref<1>>>;

// ---------- Metaprogram verification ----------

static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<RawAddLnLn>::type,
    pl::Seq<
        pl::Stage<syntax::tt::Mul,
                  exp::Build<syntax::tt::Mul, pl::Slot<0>, pl::Slot<1>>,
                  std::tuple<>,
                  syntax::tt::Ln,
                  pl::BuildArgs<pl::Result>>,
        pl::Tail<syntax::tt::Ln, pl::Result, std::tuple<>>>>,
    "rewrite::plan::derive::build_to_plan<TT RawAddLnLn> regressed");

static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<RawSubLnLn>::type,
    pl::Seq<
        pl::Stage<syntax::tt::Recip,
                  pl::Slot<1>,
                  std::tuple<pl::Slot<0>>,
                  syntax::tt::Mul,
                  pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,
        pl::Stage<syntax::tt::Mul,
                  pl::Result,
                  std::tuple<>,
                  syntax::tt::Ln,
                  pl::BuildArgs<pl::Result>>,
        pl::Tail<syntax::tt::Ln, pl::Result, std::tuple<>>>>,
    "rewrite::plan::derive::build_to_plan<TT RawSubLnLn> regressed");

static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<RawRecipMul>::type,
    pl::Seq<
        pl::Stage<syntax::tt::Recip,
                  pl::Slot<0>,
                  std::tuple<pl::Slot<1>>,
                  pl::Identity,
                  pl::BuildArgs<pl::SavedRef<0>>,
                  std::tuple<pl::Result>>,
        pl::Stage<syntax::tt::Recip,
                  pl::Result,
                  std::tuple<>,
                  syntax::tt::Mul,
                  pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,
        pl::Tail<syntax::tt::Mul, pl::Result, std::tuple<>>>>,
    "rewrite::plan::derive::build_to_plan<TT RawRecipMul> regressed");

static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<RawSubZeroLn>::type,
    pl::Seq<
        pl::Stage<syntax::tt::Recip,
                  pl::Slot<0>,
                  std::tuple<>,
                  syntax::tt::Ln,
                  pl::BuildArgs<pl::Result>>,
        pl::Tail<syntax::tt::Ln, pl::Result, std::tuple<>>>>,
    "rewrite::plan::derive::build_to_plan<TT RawSubZeroLn> regressed");

static_assert(std::is_same_v<
    typename rewrite::plan::derive::build_to_plan<RawSubSubZeroYC>::type,
    pl::Seq<
        pl::Stage<syntax::tt::Add,
                  exp::Build<syntax::tt::Add, pl::Slot<0>, pl::Slot<1>>,
                  std::tuple<>,
                  syntax::tt::Sub,
                  pl::BuildArgs<exp::Canonical<theory::tt::CanonRatZero>,
                                pl::Result>>,
        pl::Tail<syntax::tt::Sub, pl::Result, std::tuple<>>>>,
    "rewrite::plan::derive::build_to_plan<TT RawSubSubZeroYC> regressed");

}  // namespace backend::gpu::tt

namespace rewrite {

template <>
struct canonical_plan<backend::gpu::tt::RawAddLnLn> {
    using type = typename rewrite::plan::derive::build_to_plan<
        backend::gpu::tt::RawAddLnLn>::type;
};

template <>
struct canonical_plan<backend::gpu::tt::RawSubLnLn> {
    using type = typename rewrite::plan::derive::build_to_plan<
        backend::gpu::tt::RawSubLnLn>::type;
};

template <>
struct canonical_plan<backend::gpu::tt::RawRecipMul> {
    using type = typename rewrite::plan::derive::build_to_plan<
        backend::gpu::tt::RawRecipMul>::type;
};

template <>
struct canonical_plan<backend::gpu::tt::RawSubZeroLn> {
    using type = typename rewrite::plan::derive::build_to_plan<
        backend::gpu::tt::RawSubZeroLn>::type;
};

template <>
struct canonical_plan<backend::gpu::tt::RawSubSubZeroYC> {
    using type = typename rewrite::plan::derive::build_to_plan<
        backend::gpu::tt::RawSubSubZeroYC>::type;
};

}  // namespace rewrite

namespace backend::gpu::tt {

using SupportedShapes = std::tuple<
    rewrite::shapes::PureReturn,

    rewrite::shapes::ReturnCompute<rewrite::computes::RatAdd_<syntax::tt::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatSub_<syntax::tt::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatMul_<syntax::tt::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatNeg_<syntax::tt::Rat>>,

    rewrite::shapes::TailInto<syntax::tt::Mul>,
    rewrite::shapes::TailInto<syntax::tt::Sub>,
    rewrite::shapes::TailInto<syntax::tt::Add>,
    rewrite::shapes::TailInto<syntax::tt::Ln>,
    rewrite::shapes::TailInto<syntax::tt::Exp>,
    rewrite::shapes::TailInto<syntax::tt::Recip>,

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

using AllKonts =
    typename backend::gpu::CollectKontsFromShapes<SupportedShapes>::type;

template <class K>
inline constexpr uint8_t all_kont_index_v =
    backend::gpu::index_of_v<K, AllKonts>;

static_assert(std::tuple_size_v<AllKonts> <= 256,
              "TT AllKonts registry exceeds uint8_t index range; widen Decision::cont");

}  // namespace backend::gpu::tt
