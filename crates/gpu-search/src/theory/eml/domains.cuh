#pragma once

// theory::eml::domain  — domain predicates for EML.
// Each domain declares a `tag` and a constexpr `covers<Arity, Kinds>` that
// decides whether the domain is satisfied by a given (Arity, ChildKinds)
// tuple. The library's `rewrite::domain::Intersect` is specialized below
// to declare disjoint pairs.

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

struct HasUndef {
    using tag = HasUndef;
    template <class Arity, class Kinds>
    static constexpr bool covers = detail::contains_v<syntax::eml::Undef, Kinds>;
};

struct FiniteDomain {
    using tag = FiniteDomain;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        !detail::contains_v<syntax::eml::NegInf, Kinds> &&
        !detail::contains_v<syntax::eml::PosInf, Kinds> &&
        !detail::contains_v<syntax::eml::Undef,  Kinds>;
};

struct HasOneInfinite {
    using tag = HasOneInfinite;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        detail::contains_v<syntax::eml::NegInf, Kinds> ||
        detail::contains_v<syntax::eml::PosInf, Kinds>;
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
