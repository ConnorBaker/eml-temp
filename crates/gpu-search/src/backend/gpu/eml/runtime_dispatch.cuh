#pragma once

// backend::gpu::eml  — per-(Op, ChildKinds...) runtime dispatch to the
// hand-coded Case specializations in `rewrite_logic.cuh`. This is the
// residual behavior invoked by `TerminalEmit<Op>` when the theory's
// declarative rules do not cover a given kind combination.

#include <type_traits>

#include "../../../syntax/eml/kinds.cuh"
#include "../../../syntax/eml/expr.cuh"
#include "../../../flat_pool_machine.cuh"
#include "rewrite_logic.cuh"
#include "match_eval.cuh"  // ChildExprs

namespace backend::gpu::eml {

template <class Op, class... ChildKinds>
struct RuntimeDispatch;

// Binary ops.
template <class A, class B>
struct RuntimeDispatch<syntax::eml::Mul, A, B> {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const ChildExprs<A, B>& cs) {
        return MulCase<A, B>::apply(s, cs[0].template as<A>(), cs[1].template as<B>());
    }
};

template <class A, class B>
struct RuntimeDispatch<syntax::eml::Sub, A, B> {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const ChildExprs<A, B>& cs) {
        return SubCase<A, B>::apply(s, cs[0].template as<A>(), cs[1].template as<B>());
    }
};

template <class A, class B>
struct RuntimeDispatch<syntax::eml::Add, A, B> {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const ChildExprs<A, B>& cs) {
        return AddCase<A, B>::apply(s, cs[0].template as<A>(), cs[1].template as<B>());
    }
};

// Unary ops.
template <class A>
struct RuntimeDispatch<syntax::eml::Recip, A> {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const ChildExprs<A>& cs) {
        return RecipCase<A>::apply(s, cs[0].template as<A>());
    }
};

template <class A>
struct RuntimeDispatch<syntax::eml::Ln, A> {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const ChildExprs<A>& cs) {
        return done(LnCase<A>::apply(s, cs[0].template as<A>()));
    }
};

template <class A>
struct RuntimeDispatch<syntax::eml::Exp, A> {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const ChildExprs<A>& cs) {
        return done(ExpCase<A>::apply(s, cs[0].template as<A>()));
    }
};

}  // namespace backend::gpu::eml
