#pragma once

// rewrite::  — public concept set for the library's types.

#include <concepts>
#include <tuple>
#include <type_traits>

#include "match.cuh"
#include "action.cuh"
#include "program.cuh"
#include "computes.cuh"
#include "predicates.cuh"
#include "signature.cuh"

namespace rewrite {

template <class M>
concept MatchC =
    match::detail::is_var_v<M>       || match::detail::is_any_kind_v<M> ||
    match::detail::is_exactly_v<M>   || match::detail::is_rat_lit_v<M>  ||
    match::detail::is_shape_v<M>     || match::detail::is_same_id_v<M>  ||
    match::detail::is_where_v<M>     || match::detail::is_satisfies_v<M>;

template <class F>
concept ComputeC =
    computes::detail::is_library_primitive_v<F> || computes::detail::is_compose_v<F>;

template <class P>
concept PredicateC =
    predicates::detail::is_library_primitive_v<P> || predicates::detail::is_combinator_v<P>;

template <class E>
concept ExprC =
    expr::detail::is_ref_v<E> || expr::detail::is_canonical_v<E>
    || expr::detail::is_build_v<E>
    || (expr::detail::is_compute_v<E>);

template <class A>
concept ActionC =
    (action::detail::is_return_v<A> || action::detail::is_normalize_v<A>);

template <class R>
concept RuleC = requires {
    typename R::match;
    typename R::action;
    typename R::meta;
} && MatchC<typename R::match> && ActionC<typename R::action>;

template <class D>
concept DomainC = requires {
    typename D::tag;
};

template <class Sig>
concept SignatureC = requires {
    typename Sig::ops;
    typename Sig::kinds;
};

}  // namespace rewrite
