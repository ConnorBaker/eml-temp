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
#include "normalize.cuh"

namespace rewrite {

namespace detail {

// compose_types_match_v<F>: for Compose<Outer, Inners...>, verify
// Outer's input_kinds has sizeof...(Inners) entries and each Inner's
// output_kind matches Outer's corresponding input_kind. For
// non-Compose primitives the check is vacuously true.
template <class F> struct compose_types_match : std::true_type {};
template <class Outer, class... Inners>
struct compose_types_match<computes::Compose<Outer, Inners...>> {
private:
    using outer_inputs = typename Outer::input_kinds;
    static constexpr size_t n_inners = sizeof...(Inners);
    static constexpr size_t n_slots = std::tuple_size_v<outer_inputs>;

    template <size_t I, class... Is>
    static constexpr bool check_slot_impl() {
        if constexpr (I >= n_inners) {
            return true;
        } else {
            using Inner_i = std::tuple_element_t<I, std::tuple<Is...>>;
            using outer_kind_i = std::tuple_element_t<I, outer_inputs>;
            if constexpr (!std::is_same_v<typename Inner_i::output_kind, outer_kind_i>) {
                return false;
            } else {
                return check_slot_impl<I + 1, Is...>();
            }
        }
    }
public:
    static constexpr bool value =
        (n_inners == n_slots) && check_slot_impl<0, Inners...>();
};

template <class F>
inline constexpr bool compose_types_match_v = compose_types_match<F>::value;

template <class F> struct compute_well_formed
    : std::bool_constant<computes::detail::is_library_primitive_v<F>> {};

template <class Outer, class... Inners>
struct compute_well_formed<computes::Compose<Outer, Inners...>>
    : std::bool_constant<compute_well_formed<Outer>::value
                         && (compute_well_formed<Inners>::value && ...)
                         && compose_types_match_v<computes::Compose<Outer, Inners...>>> {};

template <class P> struct predicate_well_formed
    : std::bool_constant<predicates::detail::is_library_primitive_v<P>> {};
template <class A, class B>
struct predicate_well_formed<predicates::And<A, B>>
    : std::bool_constant<predicate_well_formed<A>::value && predicate_well_formed<B>::value> {};
template <class A, class B>
struct predicate_well_formed<predicates::Or<A, B>>
    : std::bool_constant<predicate_well_formed<A>::value && predicate_well_formed<B>::value> {};
template <class P>
struct predicate_well_formed<predicates::Not<P>>
    : predicate_well_formed<P> {};
template <class... Ps>
struct predicate_well_formed<predicates::All<Ps...>>
    : std::bool_constant<(predicate_well_formed<Ps>::value && ...)> {};
template <class... Ps>
struct predicate_well_formed<predicates::Any<Ps...>>
    : std::bool_constant<(predicate_well_formed<Ps>::value && ...)> {};

template <class E> struct expr_well_formed : std::false_type {};
template <int N>
struct expr_well_formed<expr::Ref<N>> : std::bool_constant<(N >= 0)> {};
template <class S>
struct expr_well_formed<expr::Canonical<S>> : std::true_type {};
template <class Op, class... Cs>
struct expr_well_formed<expr::Build<Op, Cs...>>
    : std::bool_constant<(expr_well_formed<Cs>::value && ...)> {};
template <class P, class... Cs>
struct expr_well_formed<expr::Compute<P, Cs...>>
    : std::bool_constant<compute_well_formed<P>::value
                         && (expr_well_formed<Cs>::value && ...)> {};

template <class A> struct action_well_formed : std::false_type {};
template <class E>
struct action_well_formed<action::Return<E>> : expr_well_formed<E> {};
template <class E>
struct action_well_formed<action::Normalize<E>> : expr_well_formed<E> {};

template <class M> struct match_well_formed : std::false_type {};
template <int N>
struct match_well_formed<match::Var<N>> : std::bool_constant<(N >= 0)> {};
template <class K>
struct match_well_formed<match::AnyKind<K>> : std::true_type {};
template <class S>
struct match_well_formed<match::Exactly<S>> : std::true_type {};
template <class K, int V>
struct match_well_formed<match::RatLit<K, V>> : std::true_type {};
template <int M, int N>
struct match_well_formed<match::SameId<M, N>> : std::bool_constant<(M >= 0 && N >= 0)> {};
template <class P>
struct match_well_formed<match::Where<P>> : predicate_well_formed<P> {};
template <int N, class P>
struct match_well_formed<match::Satisfies<N, P>>
    : std::bool_constant<(N >= 0) && predicate_well_formed<P>::value> {};
template <class Op, class... Ps>
struct match_well_formed<match::Shape<Op, Ps...>>
    : std::bool_constant<(match_well_formed<Ps>::value && ...)> {};

}  // namespace detail

template <class F>
concept ComputeC = detail::compute_well_formed<F>::value;

template <class P>
concept PredicateC = detail::predicate_well_formed<P>::value;

template <class E>
concept ExprC = detail::expr_well_formed<E>::value;

template <class A>
concept ActionC = detail::action_well_formed<A>::value;

template <class M>
concept MatchC = detail::match_well_formed<M>::value;

namespace detail {

// Collect Ref<N> indices used anywhere in an action expression.
template <class E> struct action_ref_indices { using type = std::tuple<>; };
template <int N>
struct action_ref_indices<expr::Ref<N>> {
    using type = std::tuple<std::integral_constant<int, N>>;
};
template <class S>
struct action_ref_indices<expr::Canonical<S>> { using type = std::tuple<>; };
template <class Op, class... Cs>
struct action_ref_indices<expr::Build<Op, Cs...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename action_ref_indices<Cs>::type>()...));
};
template <class P, class... Cs>
struct action_ref_indices<expr::Compute<P, Cs...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename action_ref_indices<Cs>::type>()...));
};
template <class E>
struct action_ref_indices<action::Return<E>>
    : action_ref_indices<E> {};
template <class E>
struct action_ref_indices<action::Normalize<E>>
    : action_ref_indices<E> {};

// Collect Var<N>/Satisfies<N,_> indices bound by a match pattern.
template <class M> struct match_var_indices { using type = std::tuple<>; };
template <int N>
struct match_var_indices<match::Var<N>> {
    using type = std::tuple<std::integral_constant<int, N>>;
};
template <int N, class P>
struct match_var_indices<match::Satisfies<N, P>> {
    using type = std::tuple<std::integral_constant<int, N>>;
};
template <class Op, class... Ps>
struct match_var_indices<match::Shape<Op, Ps...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename match_var_indices<Ps>::type>()...));
};
template <class S> struct match_var_indices<match::Exactly<S>> { using type = std::tuple<>; };
template <class K, int V> struct match_var_indices<match::RatLit<K, V>> { using type = std::tuple<>; };
template <class K> struct match_var_indices<match::AnyKind<K>> { using type = std::tuple<>; };
template <int M, int N> struct match_var_indices<match::SameId<M, N>> { using type = std::tuple<>; };
template <class P> struct match_var_indices<match::Where<P>> { using type = std::tuple<>; };

// Collect indices referenced by SameId<M,N>. SameId does not bind
// those indices; it only checks the current expression against sibling
// Var/Satisfies binders.
template <class M> struct sameid_ref_indices { using type = std::tuple<>; };
template <int M, int N>
struct sameid_ref_indices<match::SameId<M, N>> {
    using type = std::tuple<std::integral_constant<int, M>,
                            std::integral_constant<int, N>>;
};
template <class Op, class... Ps>
struct sameid_ref_indices<match::Shape<Op, Ps...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename sameid_ref_indices<Ps>::type>()...));
};
template <class P> struct sameid_ref_indices<match::Where<P>> { using type = std::tuple<>; };
template <int N, class P> struct sameid_ref_indices<match::Satisfies<N, P>> { using type = std::tuple<>; };
template <class S> struct sameid_ref_indices<match::Exactly<S>> { using type = std::tuple<>; };
template <class K, int V> struct sameid_ref_indices<match::RatLit<K, V>> { using type = std::tuple<>; };
template <class K> struct sameid_ref_indices<match::AnyKind<K>> { using type = std::tuple<>; };
template <int N> struct sameid_ref_indices<match::Var<N>> { using type = std::tuple<>; };

template <class T, class Tuple> struct tuple_has : std::false_type {};
template <class T, class H, class... Rest>
struct tuple_has<T, std::tuple<H, Rest...>>
    : std::conditional_t<std::is_same_v<T, H>, std::true_type,
                         tuple_has<T, std::tuple<Rest...>>> {};

// all_refs_bound_v<A, M>: every Ref<N> in A has a corresponding
// Var<N>/Satisfies<N,_> in M.
template <class RefIdxs, class VarIdxs> struct refs_all_bound_impl;
template <class VarIdxs>
struct refs_all_bound_impl<std::tuple<>, VarIdxs> : std::true_type {};
template <class H, class... Rest, class VarIdxs>
struct refs_all_bound_impl<std::tuple<H, Rest...>, VarIdxs>
    : std::bool_constant<tuple_has<H, VarIdxs>::value
                         && refs_all_bound_impl<std::tuple<Rest...>, VarIdxs>::value> {};

template <class A, class M>
inline constexpr bool all_refs_bound_v = refs_all_bound_impl<
    typename action_ref_indices<A>::type,
    typename match_var_indices<M>::type>::value;

template <class M>
inline constexpr bool all_sameid_refs_bound_v = refs_all_bound_impl<
    typename sameid_ref_indices<M>::type,
    typename match_var_indices<M>::type>::value;

}  // namespace detail

template <class R>
concept RuleC = requires {
    typename R::match;
    typename R::action;
    typename R::meta;
} && MatchC<typename R::match> && ActionC<typename R::action>
  && detail::all_refs_bound_v<typename R::action, typename R::match>
  && detail::all_sameid_refs_bound_v<typename R::match>;

template <class D>
concept DomainC = requires {
    typename D::tag;
};

namespace detail {
template <class T> struct is_std_tuple : std::false_type {};
template <class... Ts> struct is_std_tuple<std::tuple<Ts...>> : std::true_type {};
template <class T> inline constexpr bool is_std_tuple_v = is_std_tuple<T>::value;

// every_op_has_arity_v / every_op_has_kinds_v: every Op in Sig::ops
// must have an `ArityOf<Op>` and `KindsAllowed<Op>` specialization.
// Gates picked up at SignatureC so misuse surfaces early.
template <class Op, class = void>
struct has_arity : std::false_type {};
template <class Op>
struct has_arity<Op, std::void_t<typename ArityOf<Op>::type>> : std::true_type {};

template <class Op, class = void>
struct has_kinds : std::false_type {};
template <class Op>
struct has_kinds<Op, std::void_t<typename KindsAllowed<Op>::type>> : std::true_type {};

template <class Tuple> struct all_ops_have_arity;
template <> struct all_ops_have_arity<std::tuple<>> : std::true_type {};
template <class H, class... R>
struct all_ops_have_arity<std::tuple<H, R...>>
    : std::bool_constant<has_arity<H>::value
                         && all_ops_have_arity<std::tuple<R...>>::value> {};

template <class Tuple> struct all_ops_have_kinds;
template <> struct all_ops_have_kinds<std::tuple<>> : std::true_type {};
template <class H, class... R>
struct all_ops_have_kinds<std::tuple<H, R...>>
    : std::bool_constant<has_kinds<H>::value
                         && all_ops_have_kinds<std::tuple<R...>>::value> {};
}  // namespace detail

template <class Sig>
concept SignatureC = requires {
    typename Sig::ops;
    typename Sig::kinds;
} && detail::is_std_tuple_v<typename Sig::ops>
  && detail::is_std_tuple_v<typename Sig::kinds>
  && detail::all_ops_have_arity<typename Sig::ops>::value
  && detail::all_ops_have_kinds<typename Sig::ops>::value;

// TheoryC<T> guards that `T` carries the minimum surface the audits
// depend on: a Sig satisfying SignatureC and a NegationEncoding type.
// ProgramFor is a per-operator template; presence is checked
// indirectly by probing with `void` (any forward-declared
// `template <class> struct ProgramFor;` satisfies this). Per-Op
// specialization completeness is TheoryExhaustiveFor's job.
template <class T>
concept TheoryC = requires {
    typename T::Sig;
    typename T::NegationEncoding;
    typename T::template ProgramFor<void>;
} && SignatureC<typename T::Sig>;

// ProgramC<P>: P is a well-formed Program — exactly one Terminal, and
// it is the last element of the outermost Seq. Applies
// `NormalizeProgram`'s structural invariants to enforce the Terminal
// placement rule DESIGN §550-559 specifies. Callers that consume
// arbitrary Program trees (e.g., CanonicalProgramFor_t, the
// Lower/Interpret pipeline) can constrain their inputs with this
// concept so typos in `ProgramFor<Op>` surface at the concept
// boundary, not deep inside the interpreter.
template <class P>
concept ProgramC = program_well_formed_v<P>;

}  // namespace rewrite
