#pragma once

// theory::tt::domain  — domain predicates for TT, mirroring theory::eml.
// Each domain declares a `tag` and a constexpr `covers<Arity, Kinds>` that
// decides applicability given an (Arity, ChildKinds) tuple.

#include <tuple>
#include <type_traits>

#include "../../syntax/tt/kinds.cuh"
#include "../../rewrite/domain.cuh"

namespace theory::tt::domain {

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
    static constexpr bool covers = detail::contains_v<syntax::tt::Undef, Kinds>;
};

struct FiniteDomain {
    using tag = FiniteDomain;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        !detail::contains_v<syntax::tt::NegInf, Kinds> &&
        !detail::contains_v<syntax::tt::PosInf, Kinds> &&
        !detail::contains_v<syntax::tt::Undef,  Kinds>;
};

struct HasOneInfinite {
    using tag = HasOneInfinite;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        detail::contains_v<syntax::tt::NegInf, Kinds> ||
        detail::contains_v<syntax::tt::PosInf, Kinds>;
};

}  // namespace theory::tt::domain

namespace rewrite::domain {

template <> struct Intersect<theory::tt::domain::FiniteDomain,
                             theory::tt::domain::HasOneInfinite>
    { using type = NeverDomain; };
template <> struct Intersect<theory::tt::domain::HasOneInfinite,
                             theory::tt::domain::FiniteDomain>
    { using type = NeverDomain; };
template <> struct Intersect<theory::tt::domain::FiniteDomain,
                             theory::tt::domain::HasUndef>
    { using type = NeverDomain; };
template <> struct Intersect<theory::tt::domain::HasUndef,
                             theory::tt::domain::FiniteDomain>
    { using type = NeverDomain; };

}  // namespace rewrite::domain
