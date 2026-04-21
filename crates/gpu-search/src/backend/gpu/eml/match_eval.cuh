#pragma once

// backend::gpu::eml  — thin aliases into the generic match evaluator.
// Each template binds Tag = eml_tag so existing EML call sites keep
// the unqualified `MatchAppliesAt<M, Op, Ks...>` / `ChildExprs<Ks...>`
// / `MatchExtractBindings<M>` spellings. The underlying implementations
// live in `backend/gpu/match_eval.cuh`.

#include <cstddef>

#include "../match_eval.cuh"
#include "traits.cuh"

namespace backend::gpu::eml {

template <class... ChildKinds>
using ChildExprs = backend::gpu::ChildExprs<eml_tag, ChildKinds...>;
template <size_t N>
using Bindings = backend::gpu::Bindings<eml_tag, N>;

template <class M, class Op, class... Ks>
using MatchAppliesAt = backend::gpu::MatchAppliesAt<M, Op, Ks...>;

template <class M>
using MatchExtractBindings = backend::gpu::MatchExtractBindings<eml_tag, M>;

template <class M>
using MatchValueCheck = backend::gpu::MatchValueCheck<eml_tag, M>;

}  // namespace backend::gpu::eml
