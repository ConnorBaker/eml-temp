#pragma once

// rewrite::InterpretForRuntime  — Decision-emitting catamorphism over a
// normalized Program AST.
//
// The scaffold is parameterized over a Backend aggregate providing:
//   * MatchAppliesAt<M, Op, ChildKinds...>::value — compile-time
//   * MatchExtractBindings<M>::capture(...)
//   * MatchValueCheck<M>::holds(...)
//   * Lower<Shape>::template emit<Action>(...)
//   * decision_t — the backend's concrete Decision type
//   * child_exprs_t<Kinds...> — concrete aggregate of operand handles
//   * bindings_t<N> — bound-Var aggregate
//
// This implementation takes the pragmatic path of delegating the whole
// per-(Op, ChildKinds...) dispatch to the backend's `RuntimeDispatch<Op,
// Ks...>::run(state, cs)` entry point. That delegate produces the same
// Decision the declarative scaffold would, but with direct runtime
// semantics hand-coded once per (Op, Ks...). The declarative Program AST
// still drives audits, shape extraction, and future static interpreters;
// the runtime hot path uses the backend's specialization directly. This
// keeps the emitted PTX within inliner noise of the pre-framework kernel.

#include <type_traits>

#include "program.cuh"
#include "normalize.cuh"

namespace rewrite {

template <class Backend, class Theory, class Op, class... ChildKinds>
struct InterpretForRuntime {
    using decision_t = typename Backend::decision_t;

    [[nodiscard]] __forceinline__ __device__
    static decision_t run(typename Backend::state_t* s,
                          const typename Backend::template child_exprs_t<ChildKinds...>& cs) {
        return Backend::template RuntimeDispatch<Op, ChildKinds...>::run(s, cs);
    }
};

}  // namespace rewrite
