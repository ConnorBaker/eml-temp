#pragma once

// backend::gpu::eml  — Match evaluation handlers.
//
// MatchAppliesAt decides compile-time applicability; MatchExtractBindings
// walks the pool to collect bound Exprs; MatchValueCheck evaluates the
// runtime-only match leaves (Exactly/RatLit/SameId/Where/Satisfies).
//
// At this implementation level, runtime rule firing is entirely done by
// the per-(Op, Ks...) `RuntimeDispatch` delegates in `rewrite_logic.cuh`.
// These handlers are declared so audits and future static interpreters
// can consume them.

#include <type_traits>

#include "../../../rewrite/match.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../syntax/eml/expr.cuh"
#include "../../../flat_pool_machine.cuh"

namespace backend::gpu::eml {

template <class M, class Op, class... ChildKinds>
struct MatchAppliesAt : std::true_type {};

template <class M>
struct MatchExtractBindings {};

template <class M>
struct MatchValueCheck {
    template <class Bindings>
    [[nodiscard]] __forceinline__ __device__
    static bool holds(backend::gpu::State*, const Bindings&) { return true; }
};

}  // namespace backend::gpu::eml
