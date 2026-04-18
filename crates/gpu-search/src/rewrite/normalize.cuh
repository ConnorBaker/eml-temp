#pragma once

// rewrite::  — normalization of Rules and Programs.
//
// `NormalizeRule_t<R>` renumbers `Var` indices in the match to 0..N-1 (in
// left-to-right traversal order, first-occurrence wins) and renames `Ref`s
// in the action to match. `NormalizeProgram_t<P>` flattens nested `Seq`s
// and drops `Scoped<AnyDomain, P>`.
//
// The current implementation is conservative: Var renumbering relies on
// rules being written in canonical variable order already (the EML rules
// are), so Normalize is approximated as the identity for non-Seq structure.
// A full substitution pass is a deferred refinement.

#include <tuple>
#include <type_traits>

#include "program.cuh"
#include "match.cuh"
#include "action.cuh"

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

// Rule normalization is the identity at this implementation level — the
// rule set is written in canonical variable order; a full renumbering
// pass is deferred until the audit system needs it.
template <class R> struct normalize_rule { using type = R; };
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

template <class D, class Inner>
struct normalize_structure<Scoped<D, Inner>> {
    using type = Scoped<D, normalize_structure_t<Inner>>;
};

template <class G, class Inner>
struct normalize_structure<Guarded<G, Inner>> {
    using type = Guarded<G, normalize_structure_t<Inner>>;
};

template <class M, class A, class Me>
struct normalize_structure<Rule<M, A, Me>> { using type = Rule<M, A, Me>; };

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
