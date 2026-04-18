#pragma once

// rewrite::expr  — RHS expression algebra.

#include <type_traits>

namespace rewrite::expr {

template <int N>                   struct Ref       {};
template <class Seed>              struct Canonical {};
template <class Op, class... Args> struct Build     {};
template <class Prim, class... Args> struct Compute {};

namespace detail {

template <class T> struct is_ref       : std::false_type {};
template <int N> struct is_ref<Ref<N>> : std::true_type {};

template <class T> struct is_canonical : std::false_type {};
template <class S> struct is_canonical<Canonical<S>> : std::true_type {};

template <class T> struct is_build     : std::false_type {};
template <class Op, class... A> struct is_build<Build<Op, A...>> : std::true_type {};

template <class T> struct is_compute   : std::false_type {};
template <class P, class... A> struct is_compute<Compute<P, A...>> : std::true_type {};

template <class T> inline constexpr bool is_ref_v       = is_ref<T>::value;
template <class T> inline constexpr bool is_canonical_v = is_canonical<T>::value;
template <class T> inline constexpr bool is_build_v     = is_build<T>::value;
template <class T> inline constexpr bool is_compute_v   = is_compute<T>::value;

}  // namespace detail

}  // namespace rewrite::expr
