#pragma once

// theory::eml::domain  — domain predicates for EML.
// Each domain declares a `tag` and a constexpr `covers<Arity, Kinds>` that
// decides whether the domain is satisfied by a given (Arity, ChildKinds)
// tuple. The library's `rewrite::domain::Intersect` is specialized below
// to declare disjoint pairs.

#include <tuple>
#include <type_traits>

#include "../../syntax/eml/kinds.cuh"

namespace rewrite::domain {

// Forward declarations of the library's domain primitives. The real
// definitions live in `rewrite/`, but the EML theory only needs to
// specialize `Intersect`, so the trait shell is duplicated here.
struct AnyDomain   { using tag = AnyDomain; template <class A, class K> static constexpr bool covers = true; };
struct NeverDomain { using tag = NeverDomain; template <class A, class K> static constexpr bool covers = false; };

template <class D1, class D2> struct Conjunction {
    using tag = Conjunction;
    template <class A, class K>
    static constexpr bool covers =
        D1::template covers<A, K> && D2::template covers<A, K>;
};

template <class D1, class D2> struct Intersect { using type = Conjunction<D1, D2>; };
template <class D> struct Intersect<AnyDomain, D>    { using type = D; };
template <class D> struct Intersect<D, AnyDomain>    { using type = D; };
template <class D> struct Intersect<NeverDomain, D>  { using type = NeverDomain; };
template <class D> struct Intersect<D, NeverDomain>  { using type = NeverDomain; };
template <class D> struct Intersect<D, D>            { using type = D; };

template <class D1, class D2> using Intersect_t = typename Intersect<D1, D2>::type;
template <class D> inline constexpr bool is_empty_v = std::is_same_v<D, NeverDomain>;
template <class S1, class S2>
inline constexpr bool Overlaps_v = !is_empty_v<Intersect_t<S1, S2>>;

}  // namespace rewrite::domain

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
