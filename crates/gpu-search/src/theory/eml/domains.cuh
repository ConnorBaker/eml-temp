#pragma once

// theory::eml::domain  — domain predicates for EML.
// Each domain declares a `tag` and a constexpr `covers<Arity, Kinds>` that
// decides whether the domain is satisfied by a given (Arity, ChildKinds)
// tuple. The library's `rewrite::domain::Intersect` is specialized below
// to declare disjoint pairs.

#include <string_view>
#include <tuple>
#include <type_traits>

#include "../../syntax/eml/kinds.cuh"
#include "../../rewrite/domain.cuh"

namespace theory::eml::domain {

namespace detail {
template <class T, class Tuple> struct contains;
template <class T> struct contains<T, std::tuple<>> : std::false_type {};
template <class T, class H, class... Ts>
struct contains<T, std::tuple<H, Ts...>>
    : std::conditional_t<std::is_same_v<T, H>, std::true_type, contains<T, std::tuple<Ts...>>> {};
template <class T, class Tuple>
inline constexpr bool contains_v = contains<T, Tuple>::value;
}  // namespace detail

// Each domain declares whether its coverage decision is local to the
// immediate child kinds (so the `EgglogGenerator` renderer can translate
// it to an egglog `:when (predicate ?v0 ?v1 …)` side condition), and
// if so, names the egglog analysis relation that stands in for the
// domain's `covers` at saturation time. `FiniteDomain` and `HasUndef`
// decompose cleanly over immediate children. `HasOneInfinite` likewise
// — all three check presence/absence of specific kinds in the child
// tuple. Domains whose coverage requires deeper inspection (not
// present today) would set `egglog_decidable_from_kinds = false` and
// end up rendered into the `kernel-approximate` ruleset.

// Each Domain declares:
//   * `egglog_decidable_from_kinds` — whether the renderer can translate
//     it by examining each bound var's top constructor (vs. needing a
//     deeper structural or semantic analysis).
//   * `egglog_predicate` — the egglog analysis relation used in the
//     generated `:when` side conditions.
//   * `egglog_is_conjunction` — whether `covers` is a conjunction of
//     per-child conditions (`FiniteDomain`: all children finite) or a
//     disjunction (`HasUndef`: SOME child is undef, `HasOneInfinite`:
//     at least one child is infinite). The renderer emits a single
//     rule for conjunction domains and marks disjunction domains
//     Approximate (`:ruleset kernel-approximate`) because egglog's
//     `:when` clauses are conjunctive — emitting a disjunction
//     faithfully would require emitting the rule once per bound var,
//     which the current renderer doesn't do. Downgrading to
//     Approximate preserves correctness: the emitted rule is still
//     syntactically valid and semantically AT-MOST-AS-STRONG as the
//     kernel's.

struct HasUndef {
    using tag = HasUndef;
    template <class Arity, class Kinds>
    static constexpr bool covers = detail::contains_v<syntax::eml::Undef, Kinds>;
    static constexpr bool egglog_decidable_from_kinds = true;
    static constexpr std::string_view egglog_predicate = "has-undef";
    // Disjunction: covers iff ANY child is Undef. Emitting an AND of
    // has-undef per bound var would be strictly stricter than the
    // kernel's semantics; renderer downgrades to Approximate.
    static constexpr bool egglog_is_conjunction = false;
};

struct FiniteDomain {
    using tag = FiniteDomain;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        !detail::contains_v<syntax::eml::NegInf, Kinds> &&
        !detail::contains_v<syntax::eml::PosInf, Kinds> &&
        !detail::contains_v<syntax::eml::Undef,  Kinds>;
    static constexpr bool egglog_decidable_from_kinds = true;
    static constexpr std::string_view egglog_predicate = "finite-kind";
    // Conjunction: covers iff EVERY child has a finite top constructor.
    // AND of finite-kind per bound var is faithful.
    static constexpr bool egglog_is_conjunction = true;
};

struct HasOneInfinite {
    using tag = HasOneInfinite;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        detail::contains_v<syntax::eml::NegInf, Kinds> ||
        detail::contains_v<syntax::eml::PosInf, Kinds>;
    static constexpr bool egglog_decidable_from_kinds = true;
    static constexpr std::string_view egglog_predicate = "has-one-infinite";
    // Disjunction: covers iff at least one child is NegInf/PosInf.
    // Renderer downgrades to Approximate, same reasoning as HasUndef.
    static constexpr bool egglog_is_conjunction = false;
};

}  // namespace theory::eml::domain

// Declare disjoint pairs by specializing the library's Intersect trait.
namespace rewrite::domain {

template <> struct Intersect<theory::eml::domain::FiniteDomain,
                             theory::eml::domain::HasOneInfinite>
    { using type = NeverDomain; };
template <> struct Intersect<theory::eml::domain::HasOneInfinite,
                             theory::eml::domain::FiniteDomain>
    { using type = NeverDomain; };
template <> struct Intersect<theory::eml::domain::FiniteDomain,
                             theory::eml::domain::HasUndef>
    { using type = NeverDomain; };
template <> struct Intersect<theory::eml::domain::HasUndef,
                             theory::eml::domain::FiniteDomain>
    { using type = NeverDomain; };

}  // namespace rewrite::domain
