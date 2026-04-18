#pragma once

// rewrite::  — Program AST.
//
//   Program ::= Seq(Program*) | Scoped(D, P) | Guarded(G, P)
//              | Rule(Match, Action, Meta) | Terminal(Op)

#include "meta.cuh"

namespace rewrite {

template <class... Rs>           struct Seq      {};
template <class Domain, class R> struct Scoped   {};
template <class Guard,  class R> struct Guarded  {};

template <class M, class A, class Meta = meta::DefaultMeta>
struct Rule {
    using match  = M;
    using action = A;
    using meta   = Meta;
};

template <class Op> struct Terminal { using op = Op; };

namespace detail {

template <class T> struct is_seq       : std::false_type {};
template <class... Rs> struct is_seq<Seq<Rs...>> : std::true_type {};
template <class T> inline constexpr bool is_seq_v = is_seq<T>::value;

template <class T> struct is_scoped    : std::false_type {};
template <class D, class R> struct is_scoped<Scoped<D, R>> : std::true_type {};
template <class T> inline constexpr bool is_scoped_v = is_scoped<T>::value;

template <class T> struct is_guarded   : std::false_type {};
template <class G, class R> struct is_guarded<Guarded<G, R>> : std::true_type {};
template <class T> inline constexpr bool is_guarded_v = is_guarded<T>::value;

template <class T> struct is_rule      : std::false_type {};
template <class M, class A, class Me> struct is_rule<Rule<M, A, Me>> : std::true_type {};
template <class T> inline constexpr bool is_rule_v = is_rule<T>::value;

template <class T> struct is_terminal  : std::false_type {};
template <class Op> struct is_terminal<Terminal<Op>> : std::true_type {};
template <class T> inline constexpr bool is_terminal_v = is_terminal<T>::value;

}  // namespace detail

}  // namespace rewrite
