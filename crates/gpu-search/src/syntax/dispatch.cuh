#pragma once

// syntax  — generic kind-dispatch machinery. `visit_expr<Kinds>(e, v)`
// dispatches on `e.disc()` to `v(BasicId<Kinds, K>{})` for the matching
// K in the `Kinds` tuple, with a compile-time exhaustiveness check.
//
// Per-basis dispatch.cuh files collapse to a `using syntax::visit_expr`
// pull-in; ADL already routes unadorned `visit_expr(e, v)` calls to
// this template via the `syntax::BasicExpr<Kinds>` argument type.

#include <tuple>
#include <type_traits>
#include <utility>

#include "expr.cuh"
#include "kind_traits.cuh"

namespace syntax {

template <class Visitor, class Id, class = void>
struct CanVisitKind : std::false_type {};

template <class Visitor, class Id>
struct CanVisitKind<Visitor, Id,
    std::void_t<decltype(std::declval<Visitor&>()(Id{}))>>
    : std::true_type {};

template <class Visitor, class List>
struct VisitorExhaustive;

template <class Visitor, class... Ids>
struct VisitorExhaustive<Visitor, std::tuple<Ids...>>
    : std::bool_constant<(CanVisitKind<Visitor, Ids>::value && ...)> {};

namespace detail {

template <class Kinds, class Ks> struct id_tuple_for;
template <class Kinds, class... Ks>
struct id_tuple_for<Kinds, std::tuple<Ks...>> {
    using type = std::tuple<BasicId<Kinds, Ks>...>;
};

template <class Kinds>
using id_tuple_for_t = typename id_tuple_for<Kinds, Kinds>::type;

}  // namespace detail

template <class Kinds, class Head, class... Tail, class Visitor>
[[nodiscard]] __forceinline__ __device__
auto visit_expr_impl(BasicExpr<Kinds> e, Visitor& v, std::tuple<Head, Tail...>)
    -> decltype(v(BasicId<Kinds, Head>{}))
{
    if (e.disc() == KindTraitsFor<Kinds, Head>::disc)
        return v(e.template as<Head>());
    if constexpr (sizeof...(Tail) > 0)
        return visit_expr_impl<Kinds>(e, v, std::tuple<Tail...>{});
    __builtin_unreachable();
}

template <class Kinds, class Visitor>
[[nodiscard]] __forceinline__ __device__
auto visit_expr(BasicExpr<Kinds> e, Visitor&& v)
    -> decltype(v(BasicId<Kinds, tuple_head_t<Kinds>>{})) {
    using V = std::remove_reference_t<Visitor>;
    static_assert(VisitorExhaustive<V, detail::id_tuple_for_t<Kinds>>::value,
                  "visitor must cover every constructor");
    V& ref = v;
    return visit_expr_impl<Kinds>(e, ref, Kinds{});
}

}  // namespace syntax
