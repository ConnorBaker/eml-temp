#pragma once

// rewrite::match  — Match AST.

#include <cstdint>
#include <type_traits>

namespace rewrite::match {

template <int N>                    struct Var       {};
template <class K>                  struct AnyKind   {};
template <class Seed>               struct Exactly   {};
template <class K, int V>           struct RatLit    {};
template <class Op, class... Ps>    struct Shape     {};
template <int M, int N>             struct SameId    {};
template <class Pred>               struct Where     {};
template <int N, class Pred>        struct Satisfies {};

namespace detail {

template <class T> struct is_var       : std::false_type {};
template <int N> struct is_var<Var<N>> : std::true_type {};

template <class T> struct is_any_kind  : std::false_type {};
template <class K> struct is_any_kind<AnyKind<K>> : std::true_type {};

template <class T> struct is_exactly   : std::false_type {};
template <class S> struct is_exactly<Exactly<S>> : std::true_type {};

template <class T> struct is_rat_lit   : std::false_type {};
template <class K, int V> struct is_rat_lit<RatLit<K, V>> : std::true_type {};

template <class T> struct is_shape     : std::false_type {};
template <class Op, class... Ps> struct is_shape<Shape<Op, Ps...>> : std::true_type {};

template <class T> struct is_same_id   : std::false_type {};
template <int M, int N> struct is_same_id<SameId<M, N>> : std::true_type {};

template <class T> struct is_where     : std::false_type {};
template <class P> struct is_where<Where<P>> : std::true_type {};

template <class T> struct is_satisfies : std::false_type {};
template <int N, class P> struct is_satisfies<Satisfies<N, P>> : std::true_type {};

template <class T> inline constexpr bool is_var_v       = is_var<T>::value;
template <class T> inline constexpr bool is_any_kind_v  = is_any_kind<T>::value;
template <class T> inline constexpr bool is_exactly_v   = is_exactly<T>::value;
template <class T> inline constexpr bool is_rat_lit_v   = is_rat_lit<T>::value;
template <class T> inline constexpr bool is_shape_v     = is_shape<T>::value;
template <class T> inline constexpr bool is_same_id_v   = is_same_id<T>::value;
template <class T> inline constexpr bool is_where_v     = is_where<T>::value;
template <class T> inline constexpr bool is_satisfies_v = is_satisfies<T>::value;

}  // namespace detail

}  // namespace rewrite::match
