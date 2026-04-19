#pragma once

// rewrite::  — Signature, ArityOf, KindsAllowed.
//
// The signature is the minimal operator declaration: a list of operators
// plus per-operator arity and per-child-position kind universes.

#include <cstdint>
#include <tuple>
#include <type_traits>

namespace rewrite {

struct nullary_t {};
struct unary_t   {};
struct binary_t  {};

// ArityOf and KindsAllowed are specialized per operator in the basis's
// syntax layer (`syntax/eml/arity.cuh` for EML).
template <class Op> struct ArityOf;
template <class Op> struct KindsAllowed;

// IsCommutative<Op>: library-level customization point declaring
// whether Op's children are order-insensitive. Default false. Theories
// (or their syntax layer) specialize to true for commutative ops.
// Consumed by classify_identity_left — a left-identity rule is only
// semantically correct on commutative ops. Keeping this in the
// library (not syntax::eml::is_commutative_v) preserves the
// rewrite::-is-basis-agnostic layering from DESIGN §286.
template <class Op> struct IsCommutative : std::false_type {};
template <class Op> inline constexpr bool IsCommutative_v = IsCommutative<Op>::value;

namespace detail {

// Concatenate tuples.
template <class... Ts> struct tuple_cat_ { using type = decltype(std::tuple_cat(std::declval<Ts>()...)); };
template <class... Ts> using tuple_cat_t = typename tuple_cat_<Ts...>::type;

// Does a tuple contain T?
template <class T, class Tuple> struct contains;
template <class T> struct contains<T, std::tuple<>> : std::false_type {};
template <class T, class U, class... Us>
struct contains<T, std::tuple<U, Us...>>
    : std::conditional_t<std::is_same_v<T, U>, std::true_type, contains<T, std::tuple<Us...>>> {};
template <class T, class Tuple> inline constexpr bool contains_v = contains<T, Tuple>::value;

// Deduplicate a tuple.
template <class Seen, class Rest> struct dedupe;
template <class Seen> struct dedupe<Seen, std::tuple<>> { using type = Seen; };
template <class... Seen, class Head, class... Rest>
struct dedupe<std::tuple<Seen...>, std::tuple<Head, Rest...>>
    : std::conditional_t<
        contains_v<Head, std::tuple<Seen...>>,
        dedupe<std::tuple<Seen...>, std::tuple<Rest...>>,
        dedupe<std::tuple<Seen..., Head>, std::tuple<Rest...>>> {};
template <class Tuple> using dedupe_t = typename dedupe<std::tuple<>, Tuple>::type;

template <class... Ops>
struct kinds_union {
    using type = dedupe_t<tuple_cat_t<typename KindsAllowed<Ops>::type...>>;
};

}  // namespace detail

// Aggregate: a tuple of operators + the derived deduplicated kind universe.
template <class... Ops>
struct Signature {
    using ops   = std::tuple<Ops...>;
    using kinds = typename detail::kinds_union<Ops...>::type;
};

template <class Op>
using arity_of_t = typename ArityOf<Op>::type;

}  // namespace rewrite
