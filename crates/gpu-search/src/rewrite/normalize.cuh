#pragma once

// rewrite::  — normalization of Rules and Programs.
//
// `NormalizeRule_t<R>` renumbers `Var` indices in the match to 0..N-1 (in
// left-to-right traversal order, first-occurrence wins) and renames `Ref`s
// in the action to match. `NormalizeProgram_t<P>` flattens nested `Seq`s
// and drops `Scoped<AnyDomain, P>`.
//
// Var renumbering lets NoConflictingRules compare matches up to
// variable-name alpha-equivalence (e.g., `Shape<Mul, Var<3>, Var<1>>`
// and `Shape<Mul, Var<0>, Var<1>>` are recognized as structurally equal
// after normalization).
//
// EML rules are already written in canonical variable order, so
// normalization is a no-op for them in practice; the audit is the
// primary consumer.

#include <tuple>
#include <type_traits>

#include "program.cuh"
#include "match.cuh"
#include "action.cuh"
#include "expr.cuh"
#include "domain.cuh"

namespace rewrite {

namespace detail {

// Flatten nested Seq (e.g. Seq<Seq<A, B>, C> -> Seq<A, B, C>) into a flat
// list, preserving order. Seq<> is the empty list.
template <class P> struct flatten_one { using type = std::tuple<P>; };
template <class... Rs> struct flatten_one<Seq<Rs...>> {
    using type = decltype(std::tuple_cat(std::declval<typename flatten_one<Rs>::type>()...));
};

template <class Tuple> struct as_seq;
template <class... Rs> struct as_seq<std::tuple<Rs...>> { using type = Seq<Rs...>; };

template <class P> using flatten_seq_t =
    typename as_seq<typename flatten_one<P>::type>::type;

// ---------- Var renumbering ----------
//
// Walk a Match / Action tree threading a `Seen` tuple of integer
// constants (the original Var indices encountered, in first-occurrence
// order). Each Var<N> / Satisfies<N, _> / Ref<N> is remapped to its
// position in Seen (or appended if new).

template <int N> using int_const = std::integral_constant<int, N>;

// pos_in<T, Tuple>: 0-based position of T in Tuple, or -1 if absent.
template <class T, class Tuple> struct pos_in;
template <class T> struct pos_in<T, std::tuple<>> : std::integral_constant<int, -1> {};
template <class T, class... Rest>
struct pos_in<T, std::tuple<T, Rest...>> : std::integral_constant<int, 0> {};
template <class T, class Head, class... Rest>
struct pos_in<T, std::tuple<Head, Rest...>> {
private:
    static constexpr int tail = pos_in<T, std::tuple<Rest...>>::value;
public:
    static constexpr int value = (tail == -1) ? -1 : 1 + tail;
};

// append_if_new<T, Tuple>: Tuple if T is already in it, else Tuple with T appended.
template <class T, class Tuple> struct append_if_new {
    using type = std::conditional_t<
        pos_in<T, Tuple>::value >= 0,
        Tuple,
        decltype(std::tuple_cat(std::declval<Tuple>(),
                                std::declval<std::tuple<T>>()))>;
};

// idx_for<N, Tuple>: pos_in<int_const<N>, Tuple>; append Tuple if absent.
// Produces <new_idx, new_seen>.
template <int N, class Seen> struct idx_for {
    using key = int_const<N>;
    using new_seen = typename append_if_new<key, Seen>::type;
    static constexpr int value = (pos_in<key, Seen>::value >= 0)
        ? pos_in<key, Seen>::value
        : std::tuple_size_v<Seen>;
};

// ---------- Match renumbering ----------
//
// `renumber_match<M, Seen>` yields (new_M, new_seen). Walks M
// left-to-right; leaf Var<N> / Satisfies<N, P> either reuses an
// existing Seen position or appends.

template <class M, class Seen> struct renumber_match;

// Leaf: Var<N>.
template <int N, class Seen>
struct renumber_match<match::Var<N>, Seen> {
    using mapped   = idx_for<N, Seen>;
    using type     = match::Var<mapped::value>;
    using new_seen = typename mapped::new_seen;
};

// Leaf: Satisfies<N, P>.
template <int N, class P, class Seen>
struct renumber_match<match::Satisfies<N, P>, Seen> {
    using mapped   = idx_for<N, Seen>;
    using type     = match::Satisfies<mapped::value, P>;
    using new_seen = typename mapped::new_seen;
};

// Leaf: Exactly<Seed>, RatLit<K, V>, AnyKind<K> — no Var.
template <class Seed, class Seen>
struct renumber_match<match::Exactly<Seed>, Seen> {
    using type     = match::Exactly<Seed>;
    using new_seen = Seen;
};
template <class K, int V, class Seen>
struct renumber_match<match::RatLit<K, V>, Seen> {
    using type     = match::RatLit<K, V>;
    using new_seen = Seen;
};
template <class K, class Seen>
struct renumber_match<match::AnyKind<K>, Seen> {
    using type     = match::AnyKind<K>;
    using new_seen = Seen;
};

// Recursive: Shape<Op, Ps...>. Thread Seen through each P in order.
template <class Seen, class... Ps> struct renumber_shape_children;
template <class Seen>
struct renumber_shape_children<Seen> {
    using types    = std::tuple<>;
    using new_seen = Seen;
};
template <class Seen, class P, class... Rest>
struct renumber_shape_children<Seen, P, Rest...> {
    using first_r      = renumber_match<P, Seen>;
    using rest_r       = renumber_shape_children<typename first_r::new_seen, Rest...>;
    using types        = decltype(std::tuple_cat(
        std::declval<std::tuple<typename first_r::type>>(),
        std::declval<typename rest_r::types>()));
    using new_seen     = typename rest_r::new_seen;
};

template <class Tuple> struct tuple_to_shape;
template <class Op, class... Ps>
struct tuple_to_shape<std::tuple<Op, Ps...>> { using type = match::Shape<Op, Ps...>; };

template <class Op, class... Ps, class Seen>
struct renumber_match<match::Shape<Op, Ps...>, Seen> {
    using walker   = renumber_shape_children<Seen, Ps...>;
    using type     = typename tuple_to_shape<
        decltype(std::tuple_cat(
            std::declval<std::tuple<Op>>(),
            std::declval<typename walker::types>()))>::type;
    using new_seen = typename walker::new_seen;
};

// ---------- Action renumbering ----------
//
// Use the Seen built from the Match — so Ref<N> in the action maps to
// the same new index as Var<N> did.

template <class A, class Seen> struct renumber_action;

template <int N, class Seen>
struct renumber_action<expr::Ref<N>, Seen> {
    static constexpr int mapped = pos_in<int_const<N>, Seen>::value;
    static_assert(mapped >= 0, "Action refers to a Ref<N> with no matching Var<N> in the rule");
    using type = expr::Ref<mapped>;
};

template <class S, class Seen>
struct renumber_action<expr::Canonical<S>, Seen> {
    using type = expr::Canonical<S>;
};

template <class Op, class... Cs, class Seen>
struct renumber_action<expr::Build<Op, Cs...>, Seen> {
    using type = expr::Build<Op, typename renumber_action<Cs, Seen>::type...>;
};

template <class Prim, class... As, class Seen>
struct renumber_action<expr::Compute<Prim, As...>, Seen> {
    using type = expr::Compute<Prim, typename renumber_action<As, Seen>::type...>;
};

template <class E, class Seen>
struct renumber_action<action::Return<E>, Seen> {
    using type = action::Return<typename renumber_action<E, Seen>::type>;
};

template <class E, class Seen>
struct renumber_action<action::Normalize<E>, Seen> {
    using type = action::Normalize<typename renumber_action<E, Seen>::type>;
};

// Rule normalization: build Seen from Match, then renumber Action using
// the same Seen so Match and Action indices stay consistent.
template <class R> struct normalize_rule { using type = R; };
template <class M, class A, class Me>
struct normalize_rule<Rule<M, A, Me>> {
    using match_r = renumber_match<M, std::tuple<>>;
    using type = Rule<
        typename match_r::type,
        typename renumber_action<A, typename match_r::new_seen>::type,
        Me>;
};
template <class R> using normalize_rule_t = typename normalize_rule<R>::type;

// Walk a flattened Program and normalize every Rule leaf.
template <class Seq> struct normalize_all_rules;
template <class... Rs>
struct normalize_all_rules<Seq<Rs...>> {
    using type = Seq<normalize_rule_t<Rs>...>;
};

// Scoped / Guarded are structural wrappers — normalization recurses into
// their inner program. Terminal is unchanged.
template <class P> struct normalize_structure;
template <class P> using normalize_structure_t = typename normalize_structure<P>::type;

template <class... Rs>
struct normalize_structure<Seq<Rs...>> {
    using flat = flatten_seq_t<Seq<normalize_structure_t<Rs>...>>;
    using type = flat;
};

// Scoped<AnyDomain, Inner>: AnyDomain is the identity scope; drop it
// per DESIGN's normalization note. Nested Scoped<D, Scoped<AnyDomain,
// Inner>> collapses to Scoped<D, Inner> via the inner branch firing
// first.
template <class Inner>
struct normalize_structure<Scoped<rewrite::domain::AnyDomain, Inner>> {
    using type = normalize_structure_t<Inner>;
};

template <class D, class Inner>
struct normalize_structure<Scoped<D, Inner>> {
    using type = Scoped<D, normalize_structure_t<Inner>>;
};

template <class G, class Inner>
struct normalize_structure<Guarded<G, Inner>> {
    using type = Guarded<G, normalize_structure_t<Inner>>;
};

template <class M, class A, class Me>
struct normalize_structure<Rule<M, A, Me>> {
    using type = normalize_rule_t<Rule<M, A, Me>>;
};

template <class Op>
struct normalize_structure<Terminal<Op>> { using type = Terminal<Op>; };

}  // namespace detail

template <class R>
using NormalizeRule_t = detail::normalize_rule_t<R>;

template <class P>
using NormalizeProgram_t = detail::normalize_structure_t<P>;

template <class Theory, class Op>
using CanonicalProgramFor_t =
    NormalizeProgram_t<typename Theory::template ProgramFor<Op>::type>;

}  // namespace rewrite
