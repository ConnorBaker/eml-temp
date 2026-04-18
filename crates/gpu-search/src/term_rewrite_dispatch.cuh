#pragma once

// Generic visitor and case-audit helpers, parameterized over the EML
// kind universe in `syntax::eml::Kinds`. Consumed by the per-operator
// Case specializations in `backend/gpu/eml/rewrite_logic.cuh`.

#include "syntax/eml/expr.cuh"

namespace backend::gpu::eml {

template <class Visitor, class K, class = void>
struct CanVisitKind : std::false_type {};

template <class Visitor, class K>
struct CanVisitKind<Visitor, K,
    std::void_t<decltype(std::declval<Visitor&>()(syntax::eml::Id<K>{}))>>
    : std::true_type {};

template <class Visitor, class List>
struct VisitorExhaustive;

template <class Visitor, class... Ks>
struct VisitorExhaustive<Visitor, std::tuple<Ks...>>
    : std::bool_constant<(CanVisitKind<Visitor, Ks>::value && ...)> {};

template <class Head, class... Tail, class Visitor>
[[nodiscard]] __forceinline__ __device__
auto visit_expr_impl(syntax::eml::Expr e, Visitor& v, std::tuple<Head, Tail...>)
    -> decltype(v(syntax::eml::Id<Head>{}))
{
    if (e.disc() == syntax::eml::disc_v<Head>) return v(e.template as<Head>());
    if constexpr (sizeof...(Tail) > 0)
        return visit_expr_impl(e, v, std::tuple<Tail...>{});
    __builtin_unreachable();
}

template <class Visitor>
[[nodiscard]] __forceinline__ __device__
auto visit_expr(syntax::eml::Expr e, Visitor&& v)
    -> decltype(v(syntax::eml::Id<tuple_head_t<syntax::eml::Kinds>>{})) {
    using V = std::remove_reference_t<Visitor>;
    static_assert(VisitorExhaustive<V, syntax::eml::Kinds>::value,
                  "visitor must cover every constructor");
    V& ref = v;
    return visit_expr_impl(e, ref, syntax::eml::Kinds{});
}

template <template <class> class Case, class Result, class List>
struct UnaryCaseAudit;

template <template <class> class Case, class Result, class K, class = void>
struct HasUnaryCase : std::false_type {};

template <template <class> class Case, class Result, class K>
struct HasUnaryCase<Case, Result, K, std::void_t<
    decltype(Case<K>::handled),
    typename Case<K>::result_type
>> : std::bool_constant<
        Case<K>::handled && std::is_same_v<typename Case<K>::result_type, Result>
    > {};

template <template <class> class Case, class Result, class... Ks>
struct UnaryCaseAudit<Case, Result, std::tuple<Ks...>>
    : std::bool_constant<(HasUnaryCase<Case, Result, Ks>::value && ...)> {};

template <template <class, class> class Case, class Result, class A, class List>
struct BinaryRowAudit;

template <template <class, class> class Case, class Result, class A, class B, class = void>
struct HasBinaryCase : std::false_type {};

template <template <class, class> class Case, class Result, class A, class B>
struct HasBinaryCase<Case, Result, A, B, std::void_t<
    decltype(Case<A, B>::handled),
    typename Case<A, B>::result_type
>> : std::bool_constant<
        Case<A, B>::handled && std::is_same_v<typename Case<A, B>::result_type, Result>
    > {};

template <template <class, class> class Case, class Result, class A, class... Bs>
struct BinaryRowAudit<Case, Result, A, std::tuple<Bs...>>
    : std::bool_constant<(HasBinaryCase<Case, Result, A, Bs>::value && ...)> {};

template <template <class, class> class Case, class Result, class Rows, class Cols = Rows>
struct BinaryCaseAudit;

template <template <class, class> class Case, class Result, class... As, class Cols>
struct BinaryCaseAudit<Case, Result, std::tuple<As...>, Cols>
    : std::bool_constant<(BinaryRowAudit<Case, Result, As, Cols>::value && ...)> {};

}  // namespace backend::gpu::eml
