#pragma once

// rewrite::predicates  — library-provided predicate vocabulary.
//
// Predicates are leaf types carried inside `match::Where<Pred>` or
// `match::Satisfies<N, Pred>`. Their semantics live inside the library's
// match evaluator — a small tag-dispatched switch with no user callbacks.

#include <cstdint>
#include <type_traits>

#include "../syntax/eml/kinds.cuh"
#include "../syntax/eml/expr.cuh"

namespace rewrite::predicates {

template <class K>            struct KindEquals   {};
struct IsFinite     {};
struct IsInfinite   {};
struct IsUndef      {};
struct IsRat        {};

template <int V>              struct RatEqualsLit {};
template <int Lo, int Hi>     struct RatInRange   {};
struct RatPositive  {};
struct RatNegative  {};
struct RatZero      {};
struct RatNonZero   {};

template <int M, int N>       struct RatEq   {};
template <int M, int N>       struct RatLess {};

template <class P1, class P2> struct And {};
template <class P1, class P2> struct Or  {};
template <class P>            struct Not {};
template <class... Ps>        struct All {};
template <class... Ps>        struct Any {};

namespace detail {

template <class T> struct is_combinator : std::false_type {};
template <class A, class B> struct is_combinator<And<A, B>> : std::true_type {};
template <class A, class B> struct is_combinator<Or<A, B>>  : std::true_type {};
template <class P> struct is_combinator<Not<P>>              : std::true_type {};
template <class... Ps> struct is_combinator<All<Ps...>>      : std::true_type {};
template <class... Ps> struct is_combinator<Any<Ps...>>      : std::true_type {};

template <class T> struct is_library_primitive : std::false_type {};
template <class K> struct is_library_primitive<KindEquals<K>>   : std::true_type {};
template <>        struct is_library_primitive<IsFinite>        : std::true_type {};
template <>        struct is_library_primitive<IsInfinite>      : std::true_type {};
template <>        struct is_library_primitive<IsUndef>         : std::true_type {};
template <>        struct is_library_primitive<IsRat>           : std::true_type {};
template <int V>   struct is_library_primitive<RatEqualsLit<V>> : std::true_type {};
template <int L, int H> struct is_library_primitive<RatInRange<L, H>> : std::true_type {};
template <>        struct is_library_primitive<RatPositive>     : std::true_type {};
template <>        struct is_library_primitive<RatNegative>     : std::true_type {};
template <>        struct is_library_primitive<RatZero>         : std::true_type {};
template <>        struct is_library_primitive<RatNonZero>      : std::true_type {};
template <int M, int N> struct is_library_primitive<RatEq<M, N>>   : std::true_type {};
template <int M, int N> struct is_library_primitive<RatLess<M, N>> : std::true_type {};

template <class T> inline constexpr bool is_library_primitive_v = is_library_primitive<T>::value;
template <class T> inline constexpr bool is_combinator_v        = is_combinator<T>::value;

}  // namespace detail

}  // namespace rewrite::predicates
