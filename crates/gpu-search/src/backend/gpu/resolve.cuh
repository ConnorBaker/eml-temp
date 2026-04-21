#pragma once

// backend::gpu  — generic resolve_value metafunction. Walks a
// rewrite::expr::* action tree (Ref, Canonical, Build, Compute) and
// evaluates it into a concrete Expr against a Bindings aggregate. All
// basis-specific intern helpers are routed through
// `BasisTraits<Tag>::template intern_for<Op>`, so the same resolver
// body works for every basis.

#include <cstddef>

#include "../../rewrite/expr.cuh"
#include "basis_traits.cuh"
#include "bindings.cuh"

namespace backend::gpu {

template <class Tag, class E>
struct resolve_value;

// Ref<N>: read Bindings[N].
template <class Tag, int N>
struct resolve_value<Tag, rewrite::expr::Ref<N>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static expr_of_t<Tag> run(state_of_t<Tag>*, const Bindings<Tag, B>& b) {
        return b.values[N];
    }
};

// Canonical<Seed>: return the canonical expr.
template <class Tag, class Seed>
struct resolve_value<Tag, rewrite::expr::Canonical<Seed>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static expr_of_t<Tag> run(state_of_t<Tag>*, const Bindings<Tag, B>&) {
        return Seed::expr();
    }
};

// Build<Op>: zero args is not supported.
template <class Tag, class Op>
struct resolve_value<Tag, rewrite::expr::Build<Op>> {
    static_assert(sizeof(Op) == 0, "Build<Op> with zero args is not supported");
};

// Build<Op, Arg0>: resolve, intern-unary via traits.
template <class Tag, class Op, class Arg0>
struct resolve_value<Tag, rewrite::expr::Build<Op, Arg0>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static expr_of_t<Tag> run(state_of_t<Tag>* s, const Bindings<Tag, B>& b) {
        expr_of_t<Tag> a0 = resolve_value<Tag, Arg0>::run(s, b);
        return BasisTraits<Tag>::template intern_for<Op>(s, a0);
    }
};

// Build<Op, Arg0, Arg1>: resolve both, intern-binary via traits.
template <class Tag, class Op, class Arg0, class Arg1>
struct resolve_value<Tag, rewrite::expr::Build<Op, Arg0, Arg1>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static expr_of_t<Tag> run(state_of_t<Tag>* s, const Bindings<Tag, B>& b) {
        expr_of_t<Tag> a0 = resolve_value<Tag, Arg0>::run(s, b);
        expr_of_t<Tag> a1 = resolve_value<Tag, Arg1>::run(s, b);
        return BasisTraits<Tag>::template intern_for<Op>(s, a0, a1);
    }
};

// Compute<F, Args...>: resolve each arg, invoke F::apply.
template <class Tag, class F, class... Args>
struct resolve_value<Tag, rewrite::expr::Compute<F, Args...>> {
    template <size_t B>
    [[nodiscard]] __forceinline__ __device__
    static expr_of_t<Tag> run(state_of_t<Tag>* s, const Bindings<Tag, B>& b) {
        return F::apply(s, resolve_value<Tag, Args>::run(s, b)...);
    }
};

}  // namespace backend::gpu
