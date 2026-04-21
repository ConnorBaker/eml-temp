#pragma once

// backend::gpu::eml  — resolve rewrite::expr::* trees into concrete Exprs
// against a bindings aggregate. Used by Lower specializations.

#include "../../../rewrite/expr.cuh"
#include "../../../rewrite/computes.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../syntax/eml/expr.cuh"
#include "../../../flat_pool_machine.cuh"
#include "match_eval.cuh"

namespace backend::gpu::eml {

// ---------- Arity-polymorphic intern_for<Op> ----------
// Dispatches to intern_unary / intern_binary based on ArityOf<Op>. Honors
// the commutative-canonicalization invariant for commutative Ops.
template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern_for_unary(backend::gpu::eml::State* s, syntax::eml::Expr a) {
    static_assert(syntax::eml::is_unary_v<Op>, "intern_for_unary on non-unary Op");
    return backend::gpu::eml::intern_unary<Op>(s, a.idx());
}

template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr intern_for_binary(backend::gpu::eml::State* s,
                                    syntax::eml::Expr a, syntax::eml::Expr b) {
    static_assert(syntax::eml::is_binary_v<Op>, "intern_for_binary on non-binary Op");
    return backend::gpu::eml::intern_binary<Op>(s, a, b);
}

// ---------- resolve_value<Expr> ----------
// Turns a rewrite::expr::* node into a concrete Expr, optionally using
// bindings (for Ref<N>) and optionally constructing new pool entries
// (for nested Build). Compute nodes are handled here too.

template <class E>
struct resolve_value;

// Ref<N>: read Bindings[N].
template <int N>
struct resolve_value<rewrite::expr::Ref<N>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr run(backend::gpu::eml::State*, const Bindings<B>& b) {
        return b.values[N];
    }
};

// Canonical<Seed>: return the canonical expr.
template <class Seed>
struct resolve_value<rewrite::expr::Canonical<Seed>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr run(backend::gpu::eml::State*, const Bindings<B>&) {
        return Seed::expr();
    }
};

// Build<Op, Args...>: resolve each arg, intern.
template <class Op>
struct resolve_value<rewrite::expr::Build<Op>> {
    // No Args case — not expected, but fail compile cleanly.
    static_assert(sizeof(Op) == 0, "Build<Op> with zero args is not supported");
};

template <class Op, class Arg0>
struct resolve_value<rewrite::expr::Build<Op, Arg0>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr run(backend::gpu::eml::State* s, const Bindings<B>& b) {
        syntax::eml::Expr a0 = resolve_value<Arg0>::run(s, b);
        return intern_for_unary<Op>(s, a0);
    }
};

template <class Op, class Arg0, class Arg1>
struct resolve_value<rewrite::expr::Build<Op, Arg0, Arg1>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr run(backend::gpu::eml::State* s, const Bindings<B>& b) {
        syntax::eml::Expr a0 = resolve_value<Arg0>::run(s, b);
        syntax::eml::Expr a1 = resolve_value<Arg1>::run(s, b);
        return intern_for_binary<Op>(s, a0, a1);
    }
};

// Compute<F, Args...>: resolve each arg, invoke F::apply.
template <class F, class... Args>
struct resolve_value<rewrite::expr::Compute<F, Args...>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr run(backend::gpu::eml::State* s, const Bindings<B>& b) {
        return F::apply(s, resolve_value<Args>::run(s, b)...);
    }
};

}  // namespace backend::gpu::eml
