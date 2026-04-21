#pragma once

// theory::tt — plan-time property declarations.
// Mirror of theory::eml::plan_properties: Recip declares
// has_unwrap_rule because its recip_recip rule (InversePair<Recip, Recip>)
// makes pre-building a Recip node unsafe — the plan metaprogram must
// route such patterns through Identity + CarrySaved instead.

#include "../../rewrite/plan.cuh"
#include "../../syntax/tt/kinds.cuh"

namespace rewrite::plan {

template <>
struct has_unwrap_rule<syntax::tt::Recip> : std::true_type {};

}  // namespace rewrite::plan
