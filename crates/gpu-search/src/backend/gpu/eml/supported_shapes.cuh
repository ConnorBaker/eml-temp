#pragma once

// backend::gpu::eml::  — shape whitelist for the EML backend.
//
// `SupportedShapes` is the tuple of shape tags the backend knows how to
// lower. The library's `BackendCoversTheory` audit verifies that every
// shape produced by the theory's rules is listed here.

#include <tuple>

#include "../../../rewrite/shape.cuh"
#include "../../../rewrite/computes.cuh"
#include "../../../rewrite/expr.cuh"
#include "../../../rewrite/action.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../theory/eml/seeds.cuh"
#include "rewrite_logic.cuh"
#include "alg.cuh"

namespace backend::gpu::eml {

// Concrete Plan aliases for the CallTree rules used by the theory. Their
// tree shapes are distinct in type but their runtime lowering folds back
// into the `RuntimeDispatch<Op, ...>` delegates the backend already owns.
using PlanSubLnLn =
    rewrite::expr::Build<syntax::eml::Ln,
        rewrite::expr::Build<syntax::eml::Mul,
            rewrite::expr::Ref<0>,
            rewrite::expr::Build<syntax::eml::Recip, rewrite::expr::Ref<1>>>>;

using PlanAddLnLn =
    rewrite::expr::Build<syntax::eml::Ln,
        rewrite::expr::Build<syntax::eml::Mul,
            rewrite::expr::Ref<0>, rewrite::expr::Ref<1>>>;

using PlanRecipMul =
    rewrite::expr::Build<syntax::eml::Mul,
        rewrite::expr::Build<syntax::eml::Recip, rewrite::expr::Ref<0>>,
        rewrite::expr::Build<syntax::eml::Recip, rewrite::expr::Ref<1>>>;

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
    rewrite::shapes::CallTree<PlanRecipMul>
>;

}  // namespace backend::gpu::eml
