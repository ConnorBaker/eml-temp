#pragma once

// backend::gpu::eml  — per-(Op, ChildKinds...) runtime dispatch.
//
// `RuntimeDispatch<Op, Ks...>::run(state, cs)` produces the Decision the
// InterpretForRuntime scaffold demands. Internally it dispatches to the
// per-kind Case specialization defined in `rewrite_logic.cuh`.

#include <type_traits>

#include "../../../rewrite/match.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../syntax/eml/expr.cuh"
#include "../../../flat_pool_machine.cuh"
#include "rewrite_logic.cuh"

namespace backend::gpu::eml {

// ChildExprs aggregate used by InterpretForRuntime.
template <class... ChildKinds>
struct ChildExprs {
    syntax::eml::Expr values[sizeof...(ChildKinds)];
    __device__ syntax::eml::Expr& operator[](size_t i)       { return values[i]; }
    __device__ syntax::eml::Expr  operator[](size_t i) const { return values[i]; }
};

template <class Op, class... ChildKinds>
struct RuntimeDispatch;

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
