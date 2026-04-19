#pragma once

// theory::eml — plan-time property declarations mirroring the
// compute_properties.cuh pattern: theory-local specializations of
// rewrite-library traits that the plan metaprogram consults when
// synthesizing canonical_plan shapes.
//
// Currently carries one specialization: `has_unwrap_rule<Recip>`. The
// plan metaprogram uses this to emit `Identity` BuildOp instead of
// pre-building a Recip node that would trigger the `recip_recip`
// unwrap rule (`Recip(Recip(x)) -> x`) and lose a level mid-plan.
//
// Ln/Exp have unwrap rules (`ln_exp`, `exp_ln`) but they match the
// INNER op, so pre-building Ln(Exp(x)) is fine — the pre-built node's
// child determines whether the unwrap fires. Only the outer-Op-equals-
// BuildOp case is problematic; Recip is the sole current example.

#include "../../rewrite/plan.cuh"
#include "../../syntax/eml/kinds.cuh"

namespace rewrite::plan {

template <>
struct has_unwrap_rule<syntax::eml::Recip> : std::true_type {};

}  // namespace rewrite::plan
