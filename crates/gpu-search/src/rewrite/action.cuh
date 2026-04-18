#pragma once

// rewrite::action  — action wrappers. Split from `expr::` so the semantic
// RHS expression can be reused by interpreters that don't care about
// rewriting control (docs, egglog).

#include "expr.cuh"

namespace rewrite::action {

// Re-export the expression algebra under action:: for ergonomics.
using expr::Ref;
using expr::Canonical;
using expr::Build;
using expr::Compute;

template <class E> struct Return    {};  // result is E; no further rewriting
template <class E> struct Normalize {};  // result is E; re-enter simplifier

namespace detail {

template <class T> struct is_return    : std::false_type {};
template <class E> struct is_return<Return<E>> : std::true_type {};

template <class T> struct is_normalize : std::false_type {};
template <class E> struct is_normalize<Normalize<E>> : std::true_type {};

template <class T> inline constexpr bool is_return_v    = is_return<T>::value;
template <class T> inline constexpr bool is_normalize_v = is_normalize<T>::value;

template <class A> struct inner_of;
template <class E> struct inner_of<Return<E>>    { using type = E; };
template <class E> struct inner_of<Normalize<E>> { using type = E; };
template <class A> using inner_of_t = typename inner_of<A>::type;

}  // namespace detail

}  // namespace rewrite::action
