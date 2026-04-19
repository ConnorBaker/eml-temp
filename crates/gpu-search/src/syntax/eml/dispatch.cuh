#pragma once

// Generic kind-visitor machinery for the EML Kinds universe.
// `visit_expr(e, v)` dispatches on `e.disc()` to `v(Id<K>{})` for the
// correct kind K, with a compile-time exhaustiveness check.
//
// Framework coverage is enforced by rewrite::BackendCoversTheory<Backend,
// Theory, Sig> — this visitor only asserts that the visitor callable
// covers every kind in the EML Kinds tuple.

#include "expr.cuh"

namespace syntax::eml {

template <class Visitor, class K, class = void>
struct CanVisitKind : std::false_type {};

template <class Visitor, class K>
struct CanVisitKind<Visitor, K,
    std::void_t<decltype(std::declval<Visitor&>()(Id<K>{}))>>
    : std::true_type {};

template <class Visitor, class List>
struct VisitorExhaustive;

template <class Visitor, class... Ks>
struct VisitorExhaustive<Visitor, std::tuple<Ks...>>
    : std::bool_constant<(CanVisitKind<Visitor, Ks>::value && ...)> {};

template <class Head, class... Tail, class Visitor>
[[nodiscard]] __forceinline__ __device__
auto visit_expr_impl(Expr e, Visitor& v, std::tuple<Head, Tail...>)
    -> decltype(v(Id<Head>{}))
{
    if (e.disc() == disc_v<Head>) return v(e.template as<Head>());
    if constexpr (sizeof...(Tail) > 0)
        return visit_expr_impl(e, v, std::tuple<Tail...>{});
    __builtin_unreachable();
}

template <class Visitor>
[[nodiscard]] __forceinline__ __device__
auto visit_expr(Expr e, Visitor&& v)
    -> decltype(v(Id<tuple_head_t<Kinds>>{})) {
    using V = std::remove_reference_t<Visitor>;
    static_assert(VisitorExhaustive<V, Kinds>::value,
                  "visitor must cover every constructor");
    V& ref = v;
    return visit_expr_impl(e, ref, Kinds{});
}

}  // namespace syntax::eml
