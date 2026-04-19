#pragma once

// rewrite::expr  — RHS expression algebra.

#include <type_traits>

namespace rewrite::expr {

template <int N>      struct Ref       {};
template <class Seed> struct Canonical {};

// Build<Op, Args...> constructs a rewrite-time expression invoking Op
// on the resolved Args. Current EML theory uses only unary (1-arg)
// and binary (2-arg) Ops; the static_assert surfaces typos like
// Build<Op, A, B, C> as a direct error rather than a missing
// specialization deep in the plan metaprogram.
template <class Op, class... Args>
struct Build {
    static_assert(sizeof...(Args) == 1 || sizeof...(Args) == 2,
                  "Build<Op, Args...>: Op must be applied with 1 or 2 args. "
                  "Nullary/ternary+ forms are not part of the current "
                  "vocabulary; add support deliberately in the plan "
                  "metaprogram before using them.");
};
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
