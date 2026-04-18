#pragma once

// rewrite::domain  — library-level domain algebra.
//
// `DomainC` is the concept a theory's domain tags satisfy. `AnyDomain` /
// `NeverDomain` are the library's unit/zero; `Conjunction<D1, D2>` is the
// default Intersect. Theories specialize `Intersect<D1, D2>` for pairs
// that are known-disjoint (NeverDomain) or known-equal-after-reduction.
//
// `Overlaps_v<S1, S2>` tests whether two scopes share any covered
// (arity, kinds) tuples. Used by `NoConflictingRules` to decide
// whether two rules with equal Match could both fire in some runtime
// instantiation.

#include <type_traits>

namespace rewrite::domain {

struct AnyDomain {
    using tag = AnyDomain;
    template <class Arity, class Kinds> static constexpr bool covers = true;
};

struct NeverDomain {
    using tag = NeverDomain;
    template <class Arity, class Kinds> static constexpr bool covers = false;
};

template <class D1, class D2>
struct Conjunction {
    using tag = Conjunction;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        D1::template covers<Arity, Kinds> && D2::template covers<Arity, Kinds>;
};

// Intersect<D1, D2>::type is the scope covering (arity, kinds) tuples
// satisfying BOTH D1 and D2. Library defaults handle Any/Never and
// reflexivity; theories specialize for disjoint pairs.
template <class D1, class D2> struct Intersect { using type = Conjunction<D1, D2>; };

template <class D> struct Intersect<AnyDomain,   D>          { using type = D; };
template <class D> struct Intersect<D,           AnyDomain>  { using type = D; };
template <class D> struct Intersect<NeverDomain, D>          { using type = NeverDomain; };
template <class D> struct Intersect<D,           NeverDomain>{ using type = NeverDomain; };
template <class D> struct Intersect<D,           D>          { using type = D; };

// Explicit tie-breakers for pairs where multiple specializations above
// would apply (e.g., Intersect<AnyDomain, AnyDomain>).
template <> struct Intersect<AnyDomain,   AnyDomain>   { using type = AnyDomain; };
template <> struct Intersect<NeverDomain, NeverDomain> { using type = NeverDomain; };
template <> struct Intersect<AnyDomain,   NeverDomain> { using type = NeverDomain; };
template <> struct Intersect<NeverDomain, AnyDomain>   { using type = NeverDomain; };

template <class D1, class D2>
using Intersect_t = typename Intersect<D1, D2>::type;

template <class D>
inline constexpr bool is_empty_v = std::is_same_v<D, NeverDomain>;

template <class S1, class S2>
inline constexpr bool Overlaps_v = !is_empty_v<Intersect_t<S1, S2>>;

}  // namespace rewrite::domain
